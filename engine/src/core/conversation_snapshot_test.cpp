#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include <cuda_runtime.h>
#if defined(STRATA_HAS_KV_EXT)
#include "kv_ext_rollback.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>
#include <vector>

// The cumulative bytes requested on the exchange thread upper-bound its
// transient live allocations, even when a temporary buffer is freed in-call.
static thread_local bool count_exchange_allocations = false;
static thread_local size_t exchange_allocated_bytes = 0;
void* operator new(std::size_t n) {
    if (count_exchange_allocations) exchange_allocated_bytes += n;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

using namespace strata::core;
using namespace strata::kernels;

namespace {
// STRATA_CKPT_ASYNC=1 (the ctest entries conversation_snapshot_test_ckpt_async / _vram_slots): the checkpoint's GDN bytes land in
// the background; the test reads them at once, so it joins after each save (the engine's readers join before they read)
template <class... A> bool ckpt_save(A&&... a) {
    const bool ok = conversation_checkpoint_save(std::forward<A>(a)...);
    conversation_checkpoint_join(nullptr);
    return ok;
}
template <class... A> bool snap_save(A&&... a) {
    const bool ok = conversation_snapshot_save(std::forward<A>(a)...);
    conversation_checkpoint_join(nullptr);
    conversation_park_join();
    return ok;
}
}  // namespace

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode, bool single_host = false) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.n_pages = 24; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        if (fmt==3)
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        std::array<void*,4> mapped{};
        if (mode && single_host) {
            size_t total=0;
            for (size_t i=0;i<4;++i) total+=sizes[i];
            void* cpu=nullptr; void* alias=nullptr;
            cuda_check(cudaHostAlloc(&cpu,total,cudaHostAllocMapped));
            host.push_back(cpu);
            cuda_check(cudaHostGetDevicePointer(&alias,cpu,0));
            st.host_cpu_base=static_cast<uint8_t*>(cpu);
            st.host_device_base=static_cast<uint8_t*>(alias);
            st.host_allocation_bytes=total;
            size_t at=0;
            for (size_t i=0;i<4;++i) {
                if (sizes[i]) mapped[i]=static_cast<uint8_t*>(alias)+at;
                at+=sizes[i];
            }
        }
        if (fmt==3) {
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode && single_host) {st.host.k_q4=static_cast<uint8_t*>(mapped[0]); st.host.v_q4=static_cast<uint8_t*>(mapped[1]);}
            else if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (mode && single_host) {
                st.host.k_q=static_cast<int8_t*>(mapped[0]); st.host.v_q=static_cast<int8_t*>(mapped[1]);
                st.host.k_scale=static_cast<uint16_t*>(mapped[2]); st.host.v_scale=static_cast<uint16_t*>(mapped[3]);
            } else if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode && single_host) {st.host.k_pool=static_cast<uint16_t*>(mapped[0]); st.host.v_pool=static_cast<uint16_t*>(mapped[1]);}
            else if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); sources[4]=st.idx_pooled;
        st.idx_pooled_allocation=st.idx_pooled; st.idx_pooled_allocation_bytes=sizes[4];
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*4
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

void full_swap(int fmt, size_t a_tokens, size_t b_tokens) {
    Fixture main(fmt,1,true), draft(fmt,2,true);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=256;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state; ss.layer_hi=g.n_layers;
    ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"exchange state sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    auto ids_for=[](size_t n,int32_t base) {
        std::vector<int32_t> ids(n);
        for (size_t i=0;i<n;++i) ids[i]=base+(int32_t)i;
        return ids;
    };
    const auto ids_a=ids_for(a_tokens,100), ids_b=ids_for(b_tokens,1000);
    const std::vector<ConversationImageKey> imgs_a{{2,123}}, imgs_b{{2,456}};
    auto fill=[&](uint8_t salt, size_t tokens) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        cuda_check(cudaMemcpy(main.state.idx_pooled+(tokens/4)*g.idx_key_dim,main.state.idx_dead,
                              sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    auto capture=[&](uint8_t salt, const std::vector<int32_t>& ids,
                     const std::vector<ConversationImageKey>& imgs, bool cvec, SavedConversation& image) {
        fill(salt,ids.size());
        ConversationCheckpoint cp;
        cp.ids.assign(ids.begin(),ids.begin()+3); cp.imgs=imgs; cp.used=salt; cp.pinned=true;
        cp.plan.chunk=5; cp.plan.from=1; cp.plan.to=3; cp.plan.lend=7;
        cp.plan.pipe=0.5; cp.plan.single=true; cp.plan.chunked=true;
        check(ckpt_save(cp,ss,g,err),"exchange fixture checkpoint");
        const std::vector<ConversationCheckpoint> checkpoints{cp};
        const ConversationView view{ids,imgs,checkpoints,cvec};
        check(snap_save(image,view,ss,g,draft.state,err),"exchange fixture snapshot");
    };
    auto same=[&](const SavedConversation& x,const SavedConversation& y) {
        if (x.geometry!=y.geometry || x.cvec!=y.cvec || x.live.ids!=y.live.ids || x.live.imgs!=y.live.imgs ||
            x.live.gdn!=y.live.gdn || x.live.ple!=y.live.ple || x.live.tails!=y.live.tails ||
            x.live.dead!=y.live.dead || x.live.block_pos!=y.live.block_pos || x.kv.size()!=y.kv.size() ||
            x.checkpoints.size()!=y.checkpoints.size()) return false;
        for (size_t i=0;i<x.kv.size();++i) if (!equal(x.kv[i],y.kv[i])) return false;
        for (size_t i=0;i<x.checkpoints.size();++i) {
            const auto& a=x.checkpoints[i]; const auto& b=y.checkpoints[i];
            if (a.ids!=b.ids || a.imgs!=b.imgs || a.gdn!=b.gdn || a.ple!=b.ple || a.tails!=b.tails ||
                a.dead!=b.dead || a.block_pos!=b.block_pos || a.used!=b.used || a.pinned!=b.pinned ||
                a.plan.chunk!=b.plan.chunk || a.plan.from!=b.plan.from || a.plan.to!=b.plan.to ||
                a.plan.lend!=b.plan.lend || a.plan.pipe!=b.plan.pipe || a.plan.single!=b.plan.single ||
                a.plan.chunked!=b.plan.chunked) return false;
        }
        return true;
    };
    SavedConversation incoming, expected_a, expected_b;
    capture(177,ids_b,imgs_b,false,incoming);
    expected_b=incoming;
    capture(13,ids_a,imgs_a,true,expected_a);
    ConversationCheckpoint later=expected_a.checkpoints.front();
    later.ids.assign(ids_a.begin(),ids_a.begin()+5);
    later.pinned=false;
    expected_a.checkpoints.push_back(std::move(later));
    const ConversationView view_a{ids_a,imgs_a,expected_a.checkpoints,true};
    const ConversationView view_b{ids_b,imgs_b,expected_b.checkpoints,false};
    constexpr size_t block=37;
    ConversationSwapPlan plan;
    if (fmt==kKvF16 && a_tokens==65 && b_tokens==65) {
        // The default uses the original capture/restore/retain path, with no exchange.
        const size_t disabled=conversation_cache_swap_block_bytes(conversation_cache_swap_default_block_mib);
        check(disabled==0 && !conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,disabled,err),
              "default zero does not prepare an exchange");
        SavedConversation old_out, old_readback;
        check(snap_save(old_out,view_a,ss,g,draft.state,err) && same(old_out,expected_a),
              "default path captures the outgoing session and all checkpoints");
        ConversationCache old_cache(old_out.bytes()+incoming.bytes()+4096,2);
        check(old_cache.put(std::move(old_out)) &&
              conversation_snapshot_restore(incoming,ss,g,draft.state,err)==ConversationRestore::restored,
              "default path parks A and restores B");
        old_cache.retain(std::move(incoming.kv),int64_t(ids_b.size()),{},ids_b);
        check(old_cache.retained_bytes()>0 && snap_save(old_readback,view_b,ss,g,draft.state,err) &&
              same(old_readback,expected_b), "default path retains B's K/V after restoring it");
        check(conversation_snapshot_restore(expected_a,ss,g,draft.state,err)==ConversationRestore::restored,
              "return to A before testing the opt-in path");
        incoming=expected_b;
    }
    auto* alias_base=main.state.host_device_base;
    main.state.host_device_base=alias_base+1;
    check(!conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),
          "refuse a host alias outside the recorded mapping");
    main.state.host_device_base=alias_base;
    const size_t index_bytes=main.state.idx_pooled_allocation_bytes;
    main.state.idx_pooled_allocation_bytes=0;
    check(!conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),
          "refuse an index outside its recorded device allocation");
    main.state.idx_pooled_allocation_bytes=index_bytes;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare whole-session exchange");
    check(plan.held_bytes<incoming.bytes(),"shared B K/V is not charged a second time");
    const auto incoming_before=incoming;
    SavedConversation outgoing, readback;
    auto reject=[](size_t,size_t) { return false; };
    check(conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,reject,err)==ConversationSwap::unavailable,
          "refused admission falls back before exchange");
    check(same(incoming,incoming_before),"pre-write refusal preserves B despite reserved growth");
    check(snap_save(readback,view_a,ss,g,draft.state,err) && same(readback,expected_a),
          "pre-write refusal leaves A active");
    std::array<const uint8_t*,2> parked_address{};
    std::array<size_t,2> parked_capacity{};
    for (size_t i=0;i<2;++i) {
        incoming.kv[i].k.visit(0,1,[&](const uint8_t* p,size_t,size_t) { parked_address[i]=p; return true; });
        parked_capacity[i]=incoming.kv[i].k.bytes();
    }
    const auto* active_main=main.state.host_cpu_base;
    const auto* active_draft=draft.state.host_cpu_base;
    const auto* main_alias=main.state.host_device_base;
    const auto* draft_alias=draft.state.host_device_base;
    const auto* main_table=main.state.page_table;
    const auto* draft_table=draft.state.page_table;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare after refusal");
    const std::function<bool(size_t,size_t)> accept=[](size_t,size_t) { return true; };
    const bool measure_allocations = fmt==kKvF16 && a_tokens==65 && b_tokens==65;
    exchange_allocated_bytes = 0;
    count_exchange_allocations = measure_allocations;
    const auto swap_result = conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,accept,err);
    count_exchange_allocations = false;
    check(swap_result==ConversationSwap::swapped,"exchange A and B");
    if (measure_allocations) {
        size_t full_kv = 0;
        for (const auto& kv : expected_a.kv)
            full_kv += kv.k.size() + kv.v.size() + kv.k_scale.size() + kv.v_scale.size();
        check(full_kv > 0 && exchange_allocated_bytes > 0 && exchange_allocated_bytes <= plan.additional_bytes &&
              plan.additional_bytes - exchange_allocated_bytes < full_kv,
              "transient allocation upper bound leaves no room for a third full K/V image");
    }
    check(main.state.host_cpu_base==active_main && draft.state.host_cpu_base==active_draft &&
          main.state.host_device_base==main_alias && draft.state.host_device_base==draft_alias &&
          main.state.page_table==main_table && draft.state.page_table==draft_table,
          "exchange keeps CPU mappings, device aliases and page tables fixed");
    check(incoming.kv.empty(),"B no longer owns its old K/V segments");
    for (size_t i=0;i<2;++i) {
        outgoing.kv[i].k.visit(0,1,[&](const uint8_t* p,size_t,size_t) {
            check(p==parked_address[i],"outgoing image owns B's original segment"); return true;
        });
        if (a_tokens<=b_tokens) check(outgoing.kv[i].k.bytes()==parked_capacity[i],
                                       "no extra full K/V allocation when B has enough capacity");
    }
    check(same(outgoing,expected_a),"outgoing image retains A K/V and every checkpoint");
    check(outgoing.checkpoints.size()==2 && outgoing.checkpoints[0].pinned && outgoing.live.ids.size()==a_tokens,
          "all upstream checkpoints and the complete live session are retained");
    check(snap_save(readback,view_b,ss,g,draft.state,err) && same(readback,expected_b),
          "incoming B K/V and running state are active");
    check(ss.ple_prev[0]==ids_b[ids_b.size()-2] && ss.ple_prev[1]==ids_b.back(),"B PLE window restored");
    ConversationCache cache(outgoing.bytes()+incoming.bytes()+4096,2);
    SavedConversation other;
    other.live.ids={9999}; other.live.gdn.resize(64,1); other.cvec=false;
    check(cache.put(std::move(other)) && cache.can_fit(outgoing.bytes(),incoming.bytes()) &&
          cache.put_exchanged(std::move(outgoing),incoming.bytes()),"publish A without evicting the unrelated entry");
    check(cache.evictions()==0 && cache.size()==2 && cache.retained_bytes()==0,
          "successful publication has no retained B K/V");
    outgoing=cache.take(1);
    check(conversation_snapshot_restore(outgoing,ss,g,draft.state,err)==ConversationRestore::restored,
          "restore exchanged A");
    check(snap_save(readback,view_a,ss,g,draft.state,err) && same(readback,expected_a),"A/B/A round trip exact");

    if (fmt==kKvF16 && a_tokens==65 && b_tokens==65) {
        int mib=conversation_cache_swap_default_block_mib;
        check(parse_conversation_cache_swap_block_mib("1",mib),"parse a positive opt-in block");
        const size_t enabled=conversation_cache_swap_block_bytes(mib);
        incoming=expected_b;
        check(enabled==(size_t(1)<<20) &&
              conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,enabled,err) &&
              conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,enabled,accept,err)==ConversationSwap::swapped &&
              same(outgoing,expected_a), "positive option enables the whole-session exchange");
        check(snap_save(readback,view_b,ss,g,draft.state,err) && same(readback,expected_b),
              "positive option restores B through exchange");
        check(conversation_snapshot_restore(outgoing,ss,g,draft.state,err)==ConversationRestore::restored,
              "return to A before the post-write fault test");
    }
    incoming=expected_b;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare post-write fault");
    auto fail_restore=[&](size_t,size_t) { incoming.live.dead.pop_back(); return true; };
    check(conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,fail_restore,err)==ConversationSwap::transfer_failed,
          "failure restoring B after exchange is fatal, not a fallback");
}

void full_session(int fmt, int mode, int experts) {
    Fixture main(fmt,mode), draft(fmt==3?kKvInt8:fmt,2);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=experts;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    if (std::getenv("STRATA_TEST_BIG_GDN")) { g.ssm_state_size=64; g.ssm_v_heads=64; }   // a GDN state over 1 MiB: the async checkpoint path
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state;
    ss.layer_hi=g.n_layers; ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();   // the whole-model carve
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"whole-session geometry sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    std::vector<int32_t> ids(65);
    for (size_t i=0;i<ids.size();++i) ids[i]=(int32_t)i+1;
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    auto fill=[&](uint8_t salt) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    fill(13);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(),ids.begin()+3);
    check(ckpt_save(checkpoint,ss,g,err),"save complete running checkpoint");
    checkpoint.used = 17;
    checkpoints.push_back(std::move(checkpoint));
    const ConversationView view{ids,images,checkpoints,true};
    SavedConversation a,b,restored;
    check(snap_save(a,view,ss,g,draft.state,err),"capture complete A");
    check(a.checkpoints[0].used == 17,"upstream checkpoint LRU stamp survives capture");
    fill(177);
    check(snap_save(b,view,ss,g,draft.state,err),"capture complete B");
    {
        // disk save path: metadata + streamed K/V give the same file as the captured image
        SavedConversation meta;
        std::vector<SessionKvSource> sources;
        check(conversation_snapshot_sources(meta,sources,view,ss,g,draft.state,err),"disk-save sources");
        check(meta.kv.empty() && sources.size()==b.kv.size(),"one source per K/V layer, none captured");
        const SessionFileIdentity id{1,2};
        namespace fs=std::filesystem;
        const fs::path dir=fs::temp_directory_path()/("strata-snap-test-"+std::to_string(experts)+"-"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::string p1=(dir/"streamed.bin").string(), p2=(dir/"captured.bin").string();
        auto slurp=[](const std::string& p){ std::ifstream f(p,std::ios::binary);
            return std::vector<char>((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>()); };
        size_t n1=0,n2=0;
        check(session_file_write(p1,meta,sources,id,n1,err),"streamed session write");
        check(session_file_write(p2,b,id,n2,err),"captured session write");
        SavedConversation x,y;
        check(session_file_read(p1,id,x,n1,err) && session_file_read(p2,id,y,n2,err) && n1==n2,"both files read");
        check(x.live.gdn==y.live.gdn && x.live.dead==y.live.dead && x.live.ids==y.live.ids &&
              x.checkpoints.size()==y.checkpoints.size() && equal(x.kv[0],y.kv[0]) && equal(x.kv.back(),y.kv.back()),
              "streamed file equals captured file");
        check(slurp(p1)==slurp(p2),"streamed file is byte-identical to the captured file");
        SavedConversation no_draft, meta_no_draft, loaded;
        std::vector<SessionKvSource> no_draft_sources;
        check(snap_save(no_draft,view,ss,g,nullptr,err),"capture without MTP");
        check(conversation_snapshot_sources(meta_no_draft,no_draft_sources,view,ss,g,nullptr,err),"disk sources without MTP");
        check(no_draft_sources.size()==no_draft.kv.size() && no_draft_sources.size()+1==b.kv.size(),"no phantom draft source");
        check(session_file_write(p1,meta_no_draft,no_draft_sources,id,n1,err) && session_file_write(p2,no_draft,id,n2,err),"write no-MTP sessions");
        check(slurp(p1)==slurp(p2),"streamed no-MTP file equals captured file");
        SessionReadLimits limits;
        check(conversation_session_read_limits(limits,ss,g,nullptr,96,1,err),"no-MTP runtime read bounds");
        check(session_file_read(p1,id,loaded,n1,err,limits),"read no-MTP file under runtime bounds");
        check(!conversation_snapshot_validate(loaded,ss,g,draft.state,err),"no-MTP file refused by MTP session");
        fill(91);
        check(conversation_snapshot_restore(loaded,ss,g,nullptr,err)==ConversationRestore::restored,"restore no-MTP disk file");
        SavedConversation checked;
        check(snap_save(checked,view,ss,g,nullptr,err) && checked.live.gdn==no_draft.live.gdn &&
              checked.live.dead==no_draft.live.dead && equal(checked.kv[0],no_draft.kv[0]),"no-MTP disk round trip exact");
        check(conversation_snapshot_restore(b,ss,g,draft.state,err)==ConversationRestore::restored,"restore original fixture after no-MTP disk check");
        std::error_code ec;
        fs::remove_all(dir,ec);
        auto empty_ids=std::vector<int32_t>{};
        const ConversationView none{empty_ids,images,checkpoints,true};
        check(!conversation_snapshot_sources(meta,sources,none,ss,g,draft.state,err),"empty session refused");
    }
    check(a.live.dead!=b.live.dead,"different opening-state spare keys in regression fixture");
    auto bad=a; bad.kv.back().k.pop_back();
    check(conversation_snapshot_restore(bad,ss,g,draft.state,err)==ConversationRestore::invalid,
          "reject invalid late draft before any main-layer write");
    check(snap_save(restored,view,ss,g,draft.state,err),"capture B after refused restore");
    check(restored.live.gdn==b.live.gdn && restored.live.dead==b.live.dead &&
          equal(restored.kv[0],b.kv[0]) && equal(restored.kv[1],b.kv[1]),"refusal preserves all tested state");
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore complete A");
    check(snap_save(restored,view,ss,g,draft.state,err),"capture restored A");
    check(restored.live.gdn==a.live.gdn && restored.live.ple==a.live.ple && restored.live.tails==a.live.tails &&
          restored.live.dead==a.live.dead && restored.live.block_pos==a.live.block_pos &&
          equal(restored.kv[0],a.kv[0]) && equal(restored.kv[1],a.kv[1]),"whole-session A/B/A exactness including spare key");
    check(ss.ple_prev[0]==64 && ss.ple_prev[1]==65,"PLE token window reconstructed");
    {
        // #2409: a restore writes into the session's own buffers. After the copy stream exists (the restores above made
        // it) a restore of either image allocates nothing on the card: free memory does not move (2 MiB allocation
        // granules; 4 MiB of slack for a desktop card's other programs).
        check(conversation_copy_stream_ready(0),"this thread has its copy stream after the first restore");
        cudaDeviceSynchronize();
        size_t before=0,after=0,total=0;
        check(cudaMemGetInfo(&before,&total)==cudaSuccess,"free memory before the repeated restores");
        for(int i=0;i<6;++i)
            check(conversation_snapshot_restore(i%2?b:a,ss,g,draft.state,err)==ConversationRestore::restored,"repeated restore");
        cudaDeviceSynchronize();
        check(cudaMemGetInfo(&after,&total)==cudaSuccess,"free memory after the repeated restores");
        check((long long)after+(4ll<<20)>=(long long)before,"six more restores allocate nothing on the card");
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"A is back");
    }
    {
        // a borrowed prefix (ConversationCache::borrows): the K/V of A's first tokens and A's checkpoint there, A
        // untouched - the same bytes as restoring A whole and rewinding to that checkpoint
        const int64_t at = (int64_t) a.checkpoints[0].ids.size();
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A whole");
        check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"rewind it to its checkpoint");
        ConversationKv want_main,want_draft,got_main,got_draft;
        ConversationCheckpoint want_state,got_state;
        want_state.ids=got_state.ids=a.checkpoints[0].ids;
        check(conversation_kv_save(want_main,main.state,g,at,true,err) &&
              conversation_kv_save(want_draft,draft.state,g,at,false,err) &&
              ckpt_save(want_state,ss,g,err),"capture the rewound prefix");
        fill(201);   // another conversation in the session
        const SavedConversation untouched=a;
        check(conversation_snapshot_restore_prefix(a,(int64_t)a.live.ids.size()+1,ss,g,draft.state,err)==
                  ConversationRestore::invalid &&
              conversation_snapshot_restore_prefix(a,0,ss,g,draft.state,err)==ConversationRestore::invalid,
              "a prefix outside the image is refused");
        check(conversation_snapshot_restore_prefix(a,at,ss,g,draft.state,err)==ConversationRestore::restored,
              "restore A's prefix only");
        check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"mount the checkpoint over it");
        check(conversation_kv_save(got_main,main.state,g,at,true,err) &&
              conversation_kv_save(got_draft,draft.state,g,at,false,err) &&
              ckpt_save(got_state,ss,g,err),"capture the borrowed prefix");
        check(equal(got_main,want_main) && equal(got_draft,want_draft),
              "borrowed K/V equals the whole restore's prefix");
        check(got_state.gdn==want_state.gdn && got_state.ple==want_state.ple && got_state.tails==want_state.tails &&
              got_state.dead==want_state.dead && got_state.block_pos==want_state.block_pos,"the same running state");
        check(untouched.live.ids==a.live.ids && equal(untouched.kv[0],a.kv[0]) && equal(untouched.kv[1],a.kv[1]),
              "the parked image is unchanged");
    }
    for (int64_t dirty : {65, 3, 0}) {
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore growth fixture base");
        ConversationKvReuse reuse{a.kv,65,dirty};
        const uint8_t* original = nullptr;
        reuse.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){original=p;return true;});
        main.fill_after(91,dirty); draft.fill_after(91,std::max<int64_t>(0,dirty-1));
        cuda_check(cudaMemset(ss.gdn_state,91,sizes.gdn));
        ids.resize(70);
        for (size_t i=65;i<ids.size();++i) ids[i]=int32_t(i+1);
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        SavedConversation fresh,incremental;
        check(snap_save(fresh,view,ss,g,draft.state,err),"full capture reference after growth or rewind");
        size_t peak=0,reused=0;
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.state,peak,err),"admit incremental capture peak");
        check(snap_save(incremental,view,ss,g,draft.state,err,std::move(reuse),&reused),"capture with retained pages");
        check(incremental.bytes() <= peak,"incremental allocation stays within admitted bound");
        check(incremental.live.gdn==fresh.live.gdn && incremental.live.ple==fresh.live.ple &&
              incremental.live.dead==fresh.live.dead && equal(incremental.kv[0],fresh.kv[0]) &&
              equal(incremental.kv[1],fresh.kv[1]),"incremental capture equals full capture after growth or rewind");
        check((dirty>=4)==(reused>0),"only complete unchanged pages or rows are retained");
        incremental.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){
            check(p==original,"growth never reallocates the retained payload");return true;
        });
        check(conversation_snapshot_restore(incremental,ss,g,draft.state,err)==ConversationRestore::restored,"restore segmented incremental snapshot");
        uint64_t fingerprint=0;
        check(conversation_kv_verify(incremental.kv.back(),draft.state,g,70,false,fingerprint,err),"incremental draft authoritative and ring read-back");
        ids.resize(65);
    }
    {
        // a layer split's later stage: the same image WITHOUT the draft layer's K/V (draft == nullptr)
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A before stage images");
        size_t with_draft=0,without=0;
        check(conversation_snapshot_bytes(view,ss,g,draft.state,with_draft,err) &&
              conversation_snapshot_bytes(view,ss,g,nullptr,without,err) && without<with_draft,
              "a stage image's estimate leaves the draft out");
        SavedConversation stage,stage_b,stage_back;
        check(snap_save(stage,view,ss,g,nullptr,err),"capture a stage image");
        check(stage.kv.size()==a.kv.size()-1 && equal(stage.kv[0],a.kv[0]) && stage.live.gdn==a.live.gdn,
              "a stage image holds the session's own layers, no draft");
        check(stage.bytes()<a.bytes(),"a stage image is smaller by the draft ring");
        check(conversation_snapshot_validate(stage,ss,g,nullptr,err),"validate a stage image without a draft");
        check(!conversation_snapshot_validate(stage,ss,g,draft.state,err),"a stage image is refused where a draft is expected");
        check(!conversation_snapshot_validate(a,ss,g,nullptr,err),"an image with a draft is refused where none is expected");
        fill(201);
        check(snap_save(stage_b,view,ss,g,nullptr,err),"capture another stage state");
        check(conversation_snapshot_restore(a,ss,g,nullptr,err)==ConversationRestore::invalid,
              "restoring a draft image as a stage image is refused before any write");
        check(snap_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage_b.live.gdn &&
              equal(stage_back.kv[0],stage_b.kv[0]),"the refusal left the stage untouched");
        check(conversation_snapshot_restore(stage,ss,g,nullptr,err)==ConversationRestore::restored,"restore a stage image");
        check(snap_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage.live.gdn &&
              stage_back.live.dead==stage.live.dead && equal(stage_back.kv[0],stage.kv[0]),"stage A/B/A exactness");
        // its retained K/V: the next park copies only what changed, and equals a full capture
        ConversationKvReuse reuse{stage.kv,65,65,{}};
        SavedConversation fresh,incremental;
        size_t peak=0,reused=0;
        check(snap_save(fresh,view,ss,g,nullptr,err),"full stage capture reference");
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,nullptr,peak,err),"admit an incremental stage capture");
        check(snap_save(incremental,view,ss,g,nullptr,err,std::move(reuse),&reused),"incremental stage capture");
        check(reused>0 && incremental.bytes()<=peak && equal(incremental.kv[0],fresh.kv[0]) &&
              incremental.live.gdn==fresh.live.gdn,"an incremental stage capture reuses pages and equals a full one");
        SavedConversation split_image=stage;
        split_image.stage_images.push_back(stage);
        check(!conversation_snapshot_validate(split_image,ss,g,draft.state,err),
              "a layer split's image is refused by the whole-session form");
        ConversationKvReuse wrong{a.kv,65,65,{}};
        check(!conversation_snapshot_capture_bytes(wrong,view,ss,g,nullptr,peak,err),"a draft image's K/V is not a stage's reuse");
    }
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A after stage images");
    check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"restore early running checkpoint");
    std::vector<uint8_t> spare(sizes.dead);
    cuda_check(cudaMemcpy(spare.data(),main.state.idx_pooled,sizes.dead,cudaMemcpyDeviceToHost));
    check(spare==a.checkpoints[0].dead,"checkpoint rebuilds spare row over a later completed block");
    check(ss.ple_prev[0]==2 && ss.ple_prev[1]==3,"checkpoint PLE token window");
}
}

#if defined(STRATA_HAS_KV_EXT)
void extended_kv_capability() {
    auto g = kCompiledGeometry;
    g.family = strata::ModelFamily::Qwen4Exp;
    g.n_head = 16; g.n_head_kv = 2; g.head_dim = 256;
    g.n_layers = 40; g.qsa_interval = 4; g.idx_q_heads = 4; g.idx_key_dim = 128;
    g.idx_block = 4; g.idx_top_k = 2048;
    auto shape = qsa_shapes(g);
    KvExtPolicy p{};
    p.cuda_sm = 75;
    KvExtRoutes route{};
    auto check_gate = [&](bool accepted, const char* message, std::string_view architecture = "q4_lite") {
        check((validate_kv_ext_capability(architecture, g, shape, p, route) == nullptr) == accepted, message);
    };
    check_gate(true, "Qwen4 q4_lite capability");
    check_gate(false, "unregistered same-shaped architecture", "unregistered");
    g.family = strata::ModelFamily::Unknown;
    check_gate(false, "unregistered same-shaped model family");
    g.family = strata::ModelFamily::Qwen4Exp;
    g.qsa_interval = 2;
    check_gate(false, "wrong QSA periodic layout");
    g.qsa_interval = 4;
    shape.page_size = 8;
    check_gate(false, "wrong page size");
    shape.page_size = 4; shape.idx_dim = 64;
    check_gate(false, "wrong indexer width");
    shape.idx_dim = 128; shape.idx_block = 8;
    check_gate(false, "wrong indexer block");
    shape.idx_block = 4;
    for (auto denied : {KvExtRoutes{2}, KvExtRoutes{0, 1}, KvExtRoutes{0, 0, true},
                        KvExtRoutes{0, 0, false, true}, KvExtRoutes{0, 0, false, false, true}}) {
        route = denied;
        check_gate(false, "unsupported execution route");
    }
    route = {};
    p.cuda_sm = 74;
    check_gate(false, "pre-SM75 owner");
    p.cuda_sm = 75; p.streaming = true;
    check_gate(false, "streamed target");
    p.format = KvExtFormat::Kvarn4;
    check_gate(true, "streamed KVarN target");
    route.short_attention = true;
    check_gate(false, "short attention requires 24 query heads");
    route = {};
    route.loop_adapter = true;
#ifdef STRATA_WITH_LOOP
    check_gate(true, "streamed KVarN Loop");
    p.streaming = false;
    check_gate(true, "resident KVarN Loop");
    p.streaming = true;
    route.batch = 1;
    check_gate(false, "Loop rejects even one explicit batch slot");
    route.batch = 2;
    check_gate(false, "Loop rejects multiple slots");
    route.batch = 0;
    route.pipeline_windows = 1;
    check_gate(false, "Loop excludes pipelined windows");
#else
    check_gate(false, "Loop requires build support");
#endif
    route = {};
    route.tree_verify = true;
    check_gate(true, "streamed KVarN tree");
    p.streaming = false;
    check_gate(true, "resident KVarN tree");
    route.loop_adapter = true;
    check_gate(false, "tree rejects recurrent layers");
    route.loop_adapter = false;
    route.batch = 2;
    check_gate(false, "tree rejects batch");
    route.batch = 0;
    route.pipeline_windows = 1;
    check_gate(false, "tree rejects pipelined windows");
    p.streaming = true;
    route = {};
    for (int mode : {1, 2}) {
        route.pipeline_windows = mode;
        check_gate(true, "streamed KVarN pipeline");
        p.streaming = false;
        check_gate(true, "resident KVarN pipeline");
        p.format = KvExtFormat::K8V4;
        p.tail_tokens = 128;
        check_gate(false, "resident precision tails cannot use the pipeline");
        p.format = KvExtFormat::Kvarn4;
        p.streaming = true;
    }
    route = {};
    route.batch = 1;
    check_gate(true, "one explicit slot uses the single-request verifier");
    p.streaming = false;
    check_gate(true, "one explicit slot permits resident KVarN");
    p.format = KvExtFormat::K8V4;
    p.tail_tokens = 128;
    check_gate(true, "one explicit slot permits a resident precision tail");
    route.batch = 2;
    check_gate(false, "multiple slots reject a precision tail");
    p.format = KvExtFormat::Kvarn4;
    p.streaming = true;
    check_gate(true, "streaming supports multi-slot KVarN verification");
    route = {};
    p.format = KvExtFormat::K8V4;
    p.tail_tokens = 128;
    check_gate(false, "streaming with a legacy tail remains unsupported");
    check(!kv_ext_traits(static_cast<KvExtFormat>(99)) && !kv_ext_wire_traits(99),
          "unregistered formats have no fallback traits");
}

void extended_kv_zero_qsa_stage() {
    const auto& g = kCompiledGeometry;
    if (g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256) return;
    constexpr int64_t capacity = 256;
    KvExtPolicy policy{};
    policy.format = KvExtFormat::Kvarn4;
    policy.tail_tokens = 128; policy.rewind_horizon = 128; policy.max_context = capacity; policy.iterations = 16;
    qsa_set_kv_extended(policy);
    qsa_set_kv_q4(true);
    SessionState ss;
    void* arena = nullptr;
    const auto bytes = session_bytes(g, capacity, g.n_expert_used, 0, 2);
    cuda_check(cudaMalloc(&arena, bytes));
    const auto used = session_init(g, capacity, g.n_expert_used, arena, ss, 0, 2);
    check(used && used <= bytes && ss.qsa_alloc == 1 && ss.owned_qsa_count == 0 &&
          !ss.qsa_states[ss.qsa_primary()].extended, "zero-QSA split stage has only its legacy placeholder");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize());
    std::string err;
    check(session_extended_kv_ok(ss, err), "zero-QSA stage has no extended completion status");
    check(conversation_kv_rewind_session(ss, 3, false, err), "zero-QSA stage can rewind a nonempty live prefix");
    KvRewindBounds bounds;
    check(bounds.collect(ss, err) && bounds.available(3), "zero-QSA stage adds no rewind restriction");
    const std::vector<int32_t> ids{1, 2, 3, 4};
    const std::vector<ConversationImageKey> images;
    const std::vector<ConversationCheckpoint> checkpoints;
    const ConversationView view{ids, images, checkpoints, false};
    SavedConversation parked;
    check(conversation_snapshot_save(parked, view, ss, g, nullptr, err) && parked.live.ids == ids && parked.kv.empty(),
          "zero-QSA stage parks nonempty RAM state without a placeholder image");
    check(conversation_snapshot_restore(parked, ss, g, nullptr, err) == ConversationRestore::restored,
          "zero-QSA stage restores its running state");
    ss.owned_qsa_count = 1;
    check(!bounds.collect(ss, err), "missing real binding is a rewind error, not a cache miss");
    check(!session_extended_kv_ok(ss, err) && !conversation_kv_rewind_session(ss, 3, false, err),
          "real QSA layer with no binding fails closed");
    ss.owned_qsa_count = 0;
    auto& placeholder = ss.qsa_states[ss.qsa_primary()];
    cuda_check(cudaFreeHost(placeholder.host_step));
    cuda_check(cudaFreeHost(placeholder.host_pos));
    session_release(ss);
    delete[] ss.qsa_states;
    cuda_check(cudaFree(arena));
    qsa_set_kv_q4(false);
    qsa_set_kv_extended({});
}

#ifdef STRATA_WITH_LOOP
void extended_loop_roundtrip() {
    const auto& g = kCompiledGeometry;
    if (g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256) return;
    constexpr int64_t capacity = 256;
    KvExtPolicy policy{};
    policy.format = KvExtFormat::Kvarn4;
    policy.tail_tokens = 128; policy.rewind_horizon = 128; policy.max_context = capacity; policy.iterations = 16;
    qsa_set_kv_extended(policy);
    qsa_set_kv_q4(true);
    // Exercise a physical slot and its recurrent slot without requiring
    // trained adapter weights. Each pass owns a distinct exact row.
    SessionState ss{};
    ss.max_cells = capacity;
    ss.layer_hi = g.qsa_interval;
    ss.qsa_alloc = ss.owned_qsa_count = 2;
    ss.loop_qsa_extra = 1;
    QsaState layers[2]{};
    ss.qsa_states = layers;
    void* storage[2]{};
    const auto bytes = qsa_state_bytes(g, capacity, KvPoolRole::Target);
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaMalloc(&storage[i], bytes));
        check(qsa_state_init(g, capacity, storage[i], layers[i], KvPoolRole::Target) != 0, "Loop target");
        qsa_state_zero(layers[i], g, nullptr);
        const auto& d = layers[i].extended->binding;
        const KvExtState state{1, 0, 0, 1, 1, 0, 0, 0};
        cuda_check(cudaMemcpy(d.state, &state, sizeof(state), cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(d.k_ring, 0x10 + i, 1024));
        cuda_check(cudaMemset(d.v_ring, 0x20 + i, 1024));
    }
    const std::vector<int32_t> ids{1};
    const std::vector<ConversationImageKey> images;
    const std::vector<ConversationCheckpoint> checkpoints;
    std::string err;
    SavedConversation full, bypass;
    check(ss.verify_qsa_count(0, ss.layer_hi, g.qsa_interval) == 2 &&
          snap_save(full, ConversationView{ids, images, checkpoints, false, 2}, ss, g, nullptr, err) &&
          full.kv.size() == 2 && !equal(full.kv[0], full.kv[1]), "Loop saves distinct pass rows");
    ss.owned_qsa_count = ss.loop_qsa_count(true);
    check(ss.verify_qsa_count(0, ss.layer_hi, g.qsa_interval) == 1 &&
          snap_save(bypass, ConversationView{ids, images, checkpoints, false, 1}, ss, g, nullptr, err) &&
          bypass.kv.size() == 1 && equal(full.kv[0], bypass.kv[0]), "one-pass image omits inactive rows");
    check(conversation_snapshot_validate(full, ss, g, nullptr, err) && ss.owned_qsa_count == 1,
          "Loop preflight preserves the live pass count");
    check(conversation_snapshot_restore_prefix(full, 2, ss, g, nullptr, err) == ConversationRestore::invalid &&
          ss.owned_qsa_count == 1, "invalid borrowed prefix preserves live pass count");
    SessionReadLimits limits;
    check(conversation_session_read_limits(limits, ss, g, nullptr, capacity, 0, err) &&
          limits.max_kv_layers == 2, "Loop reader accepts either pass count");
    qsa_state_zero(layers[1], g, nullptr);
    check(conversation_snapshot_restore(full, ss, g, nullptr, err) == ConversationRestore::restored &&
          ss.owned_qsa_count == 2, "restore recurrent rows after bypass");
    check(conversation_snapshot_restore(bypass, ss, g, nullptr, err) == ConversationRestore::restored &&
          ss.owned_qsa_count == 1, "restore bypass after recurrent request");
    session_release(ss);
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaFreeHost(layers[i].host_step));
        cuda_check(cudaFreeHost(layers[i].host_pos));
        cuda_check(cudaFree(storage[i]));
    }
    qsa_set_kv_q4(false);
    qsa_set_kv_extended({});
}
#endif

void cancel_one_row_indexer(QsaState& st, const ModelGeometry& g) {
    constexpr int dim = 128, tail = 3 * dim;
    const auto shape = qsa_shapes(g);
    check(shape.idx_block == 4 && shape.idx_dim == dim, "one-row indexer geometry");
    const auto& ext = *st.extended;
    SessionState session{};
    session.qsa_states = &st;
    session.qsa_alloc = session.owned_qsa_count = 1;
    float* snapshot = nullptr;
    cuda_check(cudaMalloc(&snapshot, (tail + 2 * dim) * sizeof(float)));
    float* raw = snapshot + tail;
    float* gamma = raw + dim;
    std::array<float, tail> original{};
    std::array<float, dim> dead{}, incoming{}, weights{};
    for (int i = 0; i < tail; ++i) original[i] = float(i + 1);
    for (int i = 0; i < dim; ++i) {
        dead[i] = float(-i - 1);
        incoming[i] = float(1000 + i);
        weights[i] = 1.0f;
    }
    cuda_check(cudaMemcpy(raw, incoming.data(), sizeof(incoming), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(gamma, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
    cudaStream_t stream{};
    cuda_check(cudaStreamCreate(&stream));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cuda_check(kv_ext_snapshot_indexer(snapshot, st.idx_tail, tail, ext.verify_dead, st.idx_dead, dim,
                                       ext.verify_block_pos, st.idx_block_pos, stream, st.step));
    const QsaIndexerBuffers buffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    native_qsa_indexer_append(raw, st.step, 0, gamma, 1e-6f, buffers, shape, st.max_cells, {}, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&exec, graph, 0));

    // Replay the same graph for each tail slot, block completion, and
    // cell zero (the one append that also replaces the dead key).
    for (const int32_t pos : {8, 9, 10, 11, 0}) {
        const int32_t block = pos ? 4 : 0;
        float* spare = st.idx_pooled + (pos / 4) * dim;
        cuda_check(cudaMemcpy(st.step, &pos, sizeof(pos), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(st.idx_tail, original.data(), sizeof(original), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(st.idx_dead, dead.data(), sizeof(dead), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(spare, dead.data(), sizeof(dead), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(st.idx_block_pos, &block, sizeof(block), cudaMemcpyHostToDevice));
        cuda_check(cudaMemsetAsync(snapshot, 0xff, sizeof(original), stream));
        cuda_check(cudaMemsetAsync(ext.verify_dead, 0xff, sizeof(dead), stream));
        cuda_check(cudaMemsetAsync(ext.verify_block_pos, 0xff, sizeof(block), stream));
        cuda_check(cudaGraphLaunch(exec, stream));
        cuda_check(cudaStreamSynchronize(stream));
        std::array<float, tail> got_tail{};
        std::array<float, dim> got_dead{}, got_spare{};
        int32_t got_block = -1;
        auto read = [&] {
            cuda_check(cudaMemcpy(got_tail.data(), st.idx_tail, sizeof(got_tail), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(got_dead.data(), st.idx_dead, sizeof(got_dead), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(got_spare.data(), spare, sizeof(got_spare), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(&got_block, st.idx_block_pos, sizeof(block), cudaMemcpyDeviceToHost));
        };
        read();
        if (pos % 4 == 3)
            check(got_spare != dead && got_block == 8, "one-row append completes the open block");
        else
            check(std::equal(incoming.begin(), incoming.end(), got_tail.begin() + (pos % 4) * dim),
                  "one-row append overwrites the selected tail slot");
        if (pos == 0) check(got_dead != dead && got_spare == got_dead, "cell zero replaces the dead and spare keys");
        std::string error;
        check(rollback_extended_indexer(session, g, 0, g.qsa_interval, snapshot, pos, true, stream, error),
              "zero acceptance restores the one-row indexer");
        read();
        check(got_tail == original && got_dead == dead && got_spare == dead && got_block == block,
              "one-row cancellation restores all tail slots, dead key, pooled spare and block position");
    }
    cuda_check(cudaGraphExecDestroy(exec));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    cuda_check(cudaFree(snapshot));
}

void extended_storage(QsaState& st, const ModelGeometry& g, uint32_t end, const ConversationKv& saved) {
    SessionState ss{};
    ss.max_cells = st.max_cells;
    ss.layer_hi = g.qsa_interval;
    ss.qsa_alloc = ss.owned_qsa_count = 1;
    ss.qsa_states = &st;
    const std::vector<int32_t> ids(end, 17), shorter(end - 27, 17);
    const std::vector<ConversationImageKey> images;
    const std::vector<ConversationCheckpoint> checkpoints;
    const ConversationView view{ids, images, checkpoints, false};
    const ConversationView prefix{shorter, images, checkpoints, false};
    std::string err;
    SavedConversation image;
    check(conversation_snapshot_save(image, view, ss, g, nullptr, err), "park KVarN session");
    auto& kv = image.kv.front();
    const char* async = std::getenv("STRATA_PARK_ASYNC");
    const char* budget = std::getenv("STRATA_PARK_VRAM_MIB");
    if (async && *async == '1') {
        check(image.pending && kv.landing, "extended park launched a background copy");
        if (budget && std::atoll(budget) >= 64)
            check(kv.dev_tag && kv.pending && conversation_detail::extended_slot(kv, 4, kv.pooled.size()) &&
                  (st.kv_mode || conversation_detail::extended_slot(kv, 0, kv.k.size())),
                  "retained slot contains index and resident records");
    }
    check(conversation_snapshot_restore(image, ss, g, nullptr, err) == ConversationRestore::restored,
          "restore immediately after park");
    conversation_park_join();
    check((!kv.landing || kv.landing->load() == ConversationKv::Landing::ready) && equal(kv, saved),
          "background copy lands every committed plane");
    if (kv.dev_tag) {
        // Distinguish a device hit from a transparent host fallback.
        auto original = kv.pooled;
        kv.pooled.visit(0, kv.pooled.size(), [](uint8_t* p, size_t n, size_t) {
            for (size_t i = 0; i < n; ++i) p[i] ^= 0xff;
            return true;
        });
        ConversationKv actual;
        check(conversation_kv_restore(kv, st, g, end, true, err) &&
              conversation_kv_save(actual, st, g, end, true, err) && equal(actual, saved),
              "retained slot restored without reading stale host index");
        kv.pooled = std::move(original);
        check(conversation_park_vram_release_all() && !conversation_detail::extended_slot(kv, 4, 1) &&
              conversation_kv_restore(kv, st, g, end, true, err), "eviction falls back to completed host bytes");
    }
    SessionReadLimits limits;
    SavedConversation loaded;
    const auto path = std::filesystem::temp_directory_path() /
        ("strata-kvarn-park-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    size_t bytes = 0;
    const SessionFileIdentity id{1, 2};
    // The RAM-floor path writes a fresh park immediately, with neither a
    // restore nor a join between the background launch and serialization.
    SavedConversation fresh;
    check(conversation_session_read_limits(limits, ss, g, nullptr, end, 0, err) &&
          conversation_snapshot_save(fresh, view, ss, g, nullptr, err) &&
          session_file_write(path.string(), fresh, id, bytes, err) &&
          (!fresh.kv.front().landing || fresh.kv.front().landing->load() == ConversationKv::Landing::ready),
          "immediate spill waits for host copies");
    check(session_file_read(path.string(), id, loaded, bytes, err, limits) && equal(loaded.kv.front(), saved) &&
          conversation_snapshot_restore(loaded, ss, g, nullptr, err) == ConversationRestore::restored,
          "spill, read and restore extended v2 session");
    std::filesystem::remove(path);
    kv.landing = std::make_shared<std::atomic<ConversationKv::Landing>>(ConversationKv::Landing::failed);
    check(!conversation_snapshot_validate(image, ss, g, nullptr, err) &&
          !session_file_write(path.string(), image, id, bytes, err) && !std::filesystem::exists(path) &&
          !write_kv_ext(kv, end, [](const auto&) {}, [](const auto&, size_t, size_t, bool) {}),
          "failed async copy cannot be restored or spilled");
    if (st.kv_mode == 1 && !async && !std::getenv("STRATA_CKPT_ASYNC") &&
        !std::getenv("STRATA_SNAPSHOT_VERIFY") && !std::getenv("STRATA_SNAPSHOT_FULL_CAPTURE") &&
        !std::getenv("STRATA_CKPT_REREAD")) {
        check(conversation_kv_restore_prefix(saved, st, g, end, shorter.size(), true, err), "prepare shorter active session");
        const auto& d = st.extended->binding;
        cuda_check(cudaMemset(d.k_records, 0x39, 128));
        cuda_check(cudaMemset(d.v_ring, 0x25, st.extended->layout.ring_bytes / 2));
        cuda_check(cudaDeviceSynchronize());
        ConversationKv expected, actual;
        check(conversation_kv_save(expected, st, g, shorter.size(), true, err), "capture expected outgoing image");
        ConversationSwapPlan plan;
        SavedConversation outgoing;
        constexpr size_t block = 4096;
        auto exchange = [&](SavedConversation& in, SavedConversation& out, const ConversationView& active, bool allow) {
            check(conversation_snapshot_swap_prepare(plan, in, active, ss, g, nullptr, block, err),
                  "prepare mapped record exchange");
            return conversation_snapshot_swap(plan, in, out, active, ss, g, block,
                [&](size_t actual_bytes, size_t held) {
                    return allow && actual_bytes <= plan.image_bytes && held <= plan.held_bytes;
                }, err);
        };
        check(exchange(loaded, outgoing, prefix, false) == ConversationSwap::unavailable &&
              equal(loaded.kv.front(), saved), "denied swap preserves the incoming image");
        check(exchange(loaded, outgoing, prefix, true) == ConversationSwap::swapped &&
              equal(outgoing.kv.front(), expected) && conversation_kv_save(actual, st, g, end, true, err) &&
              equal(actual, saved), "swap restores longer records and exact history");
        check(exchange(outgoing, loaded, view, true) == ConversationSwap::swapped &&
              equal(loaded.kv.front(), saved) && conversation_kv_save(actual, st, g, shorter.size(), true, err) &&
              equal(actual, expected), "reverse swap restores shorter records and exact history");
        check(conversation_kv_restore(saved, st, g, end, true, err), "restore fixture after swap");
    }
}

void extended_kv_roundtrip(KvExtFormat format, uint32_t tail_tokens = 128, bool stream = false) {
    const auto id = static_cast<uint32_t>(format);
    const auto k_bits = kv_ext_kvarn_k_bits(id), v_bits = kv_ext_kvarn_v_bits(id);
    const bool records = k_bits != 0;
    const uint32_t end = stream ? 4096 + 665 : records ? 665 : 2713;
    const uint32_t capacity = stream ? 16384 : end + 512;
    const uint32_t prefix_end = end - 27;
    const auto g = kCompiledGeometry;
    if (g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256) return;
    KvExtPolicy policy;
    policy.format = format;
    policy.max_context = capacity;
    policy.tail_tokens = records ? tail_tokens : 2048;
    policy.rewind_horizon = 128;
    policy.iterations = records ? 16 : 0;
    policy.streaming = stream;
    qsa_set_kv_resident(stream ? 4097 : 0);
    const auto storage = records ? kv_ext_traits(format)->draft_format : format;
    qsa_set_kv_q4(storage == KvExtFormat::Q4_0);
    qsa_set_kv_int8(storage == KvExtFormat::Int8 || storage == KvExtFormat::Fp8);
    qsa_set_kv_hybrid(format == KvExtFormat::K8V4);
    kv_set_fp8(format == KvExtFormat::Fp8);
    qsa_set_kv_extended(policy);
    if (std::string_view(kGeometryName) == "q4_lite" && (records || format == KvExtFormat::K8V4)) {
        int device = 0;
        cuda_check(cudaGetDevice(&device));
        KvExtOptions opts;
        check(opts.parse("--k", records ? "kvarn" + std::to_string(k_bits) : "int8") &&
              opts.parse("--v", records ? "kvarn" + std::to_string(v_bits) : "q4_0") &&
              opts.parse("--kv-tail", std::to_string(policy.tail_tokens)), "parse both cache sides and tail");
        std::string base = "fp16";
        KvExtPolicy configured{};
        check(!configure_kv_ext(base, opts, capacity, stream ? 4097 : 0, device, {}, {}, configured) &&
              base == kv_ext_traits(format)->name && configured.format == format &&
              configured.tail_tokens == policy.tail_tokens && configured.iterations == policy.iterations &&
              qsa_kv_extended() && qsa_kv_hybrid() == (format == KvExtFormat::K8V4) &&
              qsa_kv_q4() == (storage == KvExtFormat::Q4_0) && qsa_kv_int8() == (storage == KvExtFormat::Int8),
              "configured target and draft flags match the selected pair");
    }
    QsaState st;
    void* arena = nullptr;
    const auto bytes = qsa_state_bytes(g, capacity, KvPoolRole::Target);
    cuda_check(cudaMalloc(&arena, bytes));
    const auto allocated = qsa_state_init(g, capacity, arena, st, KvPoolRole::Target);
    check(allocated && allocated <= bytes && st.extended,
          "extended state fits its session byte estimate");
    if (stream) {
        check(st.kv_mode == 1 && st.n_slots == 1025 && st.extended->cache.pages == st.page_table,
              "streamed state rounds its resident capacity up to a whole page");
        check(st.host_allocation_bytes == st.extended->layout.k_plane_bytes + st.extended->layout.v_plane_bytes,
              "streamed backing covers both logical planes");
    }
    if (format == KvExtFormat::K8V4) {
        // The tail changes only the target. The draft must still qualify
        // for the same batched prompt path and use identically sized pools.
        uint64_t plain_bytes = 0;
        for (bool tail : {false, true}) {
            qsa_set_kv_extended(tail ? policy : KvExtPolicy{});
            QsaState draft;
            const auto size = qsa_state_bytes(g, capacity, KvPoolRole::Draft, false);
            if (!tail) plain_bytes = size;
            check(size == plain_bytes && size > 0, "tail preserves the draft memory estimate");
            void* storage = nullptr;
            cuda_check(cudaMalloc(&storage, size));
            const auto used = qsa_state_init(g, capacity, storage, draft, KvPoolRole::Draft, &st);
            check(used && used <= size && draft.kv_int8 && !draft.kv_hybrid && !draft.kv_q4 &&
                  !draft.extended && draft.k_q && draft.v_q && draft.k_scale && draft.v_scale &&
                  st.kv_hybrid && qsa_kv_hybrid() && !qsa_kv_int8(), "K8V4 target keeps a plain INT8 draft");
            cuda_check(cudaFreeHost(draft.host_step));
            cuda_check(cudaFreeHost(draft.host_pos));
            cuda_check(cudaFree(storage));
        }
    }
    qsa_state_zero(st, g, nullptr);
    const auto& x = *st.extended;
    const auto& d = x.binding;
    const uint32_t group = kv_ext_group_size(d);
    check(d.format == (uint32_t) policy.format && d.record_bytes == kv_ext_kvarn_record_bytes(k_bits),
          "descriptor carries the exact width and stride");
    check(x.layout.k_group_bytes == 4 * d.record_bytes &&
          x.layout.v_group_bytes == 4 * kv_ext_kvarn_record_bytes(v_bits),
          "record sizing per group and side");
    const uint32_t from = kv_ext_retained_lower_bound(end, d.tail_tokens, d.rewind_horizon, group);
    const uint32_t sealed = kv_ext_sealed_until(end, d.tail_tokens, group);
    const KvExtState state{end, sealed, from, 100, end, sealed, 0, 0};
    constexpr int window_rows = std::max(kWindowMaxT, kVerifyLongT);
    check(d.v_ring - d.k_ring == x.layout.ring_capacity * 512u &&
          x.v_current - x.k_current == (int64_t) window_rows * 512,
          "exact ring and current planes have one FP16 row per head and side");
    cuda_check(cudaMemset(d.k_ring, 0x14, x.layout.ring_bytes / 2));
    cuda_check(cudaMemset(d.v_ring, 0x15, x.layout.ring_bytes / 2));
    if (records) {
        cuda_check(cudaMemset(d.k_records, 0x16, x.layout.k_plane_bytes));
        cuda_check(cudaMemset(d.v_records, 0x17, x.layout.v_plane_bytes));
        if (st.k_q4 || st.v_q4 || st.k_q || st.v_q || st.k_pool || st.v_pool)
            std::fprintf(stderr, "KVarN%u has legacy body storage (format=%u, stride=%u)\n", k_bits, d.format, d.record_bytes);
        check(!st.k_q4 && !st.v_q4 && !st.k_q && !st.v_q && !st.k_pool && !st.v_pool,
              "KVarN state has no legacy body allocation");
    }
    if (!records) {
        if (st.k_q4) cuda_check(cudaMemset(st.k_q4, 0x28, uint64_t(st.n_pages) * 4 * 288));
        if (st.v_q4) cuda_check(cudaMemset(st.v_q4, 0x29, uint64_t(st.n_pages) * 4 * 288));
        if (st.k_q) cuda_check(cudaMemset(st.k_q, 0x2a, uint64_t(st.n_pages) * 4 * 512));
        if (st.v_q) cuda_check(cudaMemset(st.v_q, 0x2b, uint64_t(st.n_pages) * 4 * 512));
        if (st.k_scale) cuda_check(cudaMemset(st.k_scale, 0x2c, uint64_t(st.n_pages) * 4 * 16));
        if (st.v_scale) cuda_check(cudaMemset(st.v_scale, 0x2d, uint64_t(st.n_pages) * 4 * 16));
    }
    cuda_check(cudaMemcpy(d.state, &state, sizeof(state), cudaMemcpyHostToDevice));
    cuda_check(cudaDeviceSynchronize());
    if (stream) {
        // Read every committed group through a smaller CLOCK cache. The
        // subsequent snapshot must still contain even the evicted pages.
        int32_t* ids = nullptr;
        std::vector<int32_t> selected(2048);
        cuda_check(cudaMalloc(&ids, selected.size() * sizeof(int32_t)));
        for (uint32_t pos = 0; pos < sealed; pos += 2048) {
            const int width = std::min(2048, int(sealed - pos));
            for (int i = 0; i < width; ++i) selected[i] = pos + i;
            const int32_t steps[kStepCount]{int(end), int(end + 1), int(end / 4), width};
            cuda_check(cudaMemcpy(ids, selected.data(), width * sizeof(int32_t), cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(st.step, steps, sizeof(steps), cudaMemcpyHostToDevice));
            qsa_kv_resolve(st, g, ids, st.step, 1, width, nullptr);
        }
        cuda_check(cudaDeviceSynchronize());
        cuda_check(cudaFree(ids));
        const auto stats = kv_stream_counters(st.map);
        check(stats.misses == sealed / 4 && stats.misses > st.n_slots && !stats.overflow,
              "streamed round trip begins after eviction");
    }
    std::string error;
    ConversationKv saved, restored;
    const bool captured = conversation_kv_save(saved, st, g, end, true, error);
    if (!captured) std::fprintf(stderr, "%s\n", error.c_str());
    check(captured, "extended K/V capture");
    if (format == KvExtFormat::Kvarn4) extended_storage(st, g, end, saved);
    if (records) {
        QsaState slot;
        void* storage = nullptr;
        cuda_check(cudaMalloc(&storage, bytes));
        const auto used = qsa_state_init(g, capacity, storage, slot, KvPoolRole::Target, &st);
        check(used && used <= bytes && slot.extended && slot.extended->binding.state != d.state &&
              (!stream || (slot.map.ctl != st.map.ctl && slot.page_table != st.page_table)),
              "batch slot owns its state and streamed mapping");
        SessionState slot_session{};
        slot_session.qsa_states = &slot;
        slot_session.qsa_alloc = slot_session.owned_qsa_count = 1;
        const auto slot_key = session_kv_graph_key(slot_session);
        slot.kv_mode ^= 1;
        check(!(slot_key == session_kv_graph_key(slot_session)), "changing slot residency invalidates captured graphs");
        slot.kv_mode ^= 1;
        qsa_state_zero(slot, g, nullptr);
        cuda_check(cudaDeviceSynchronize());
        ConversationKv copy;
        check(conversation_kv_copy(st, slot, g, end, true, error) &&
              conversation_kv_save(copy, slot, g, end, true, error) && equal(copy, saved),
              "slot admission copies the exact ring, authoritative records and pooled keys");
        check(!conversation_kv_copy(st, slot, g, end - 165, true, error) &&
              conversation_kv_save(copy, slot, g, end, true, error) && equal(copy, saved),
              "a recycled checkpoint leaves the destination slot untouched");
        int32_t* verdict = nullptr;
        float* values = nullptr;
        cuda_check(cudaMalloc(&verdict, 3 * sizeof(*verdict)));
        cuda_check(cudaMalloc(&values, 2 * 512 * sizeof(float)));
        cuda_check(cudaMemset(values, 0, 2 * 512 * sizeof(float)));
        const int32_t steps[kStepCount]{int(end), int(end + 1), int(end / 4), 0};
        cuda_check(cudaMemcpy(slot.step, steps, sizeof(steps), cudaMemcpyHostToDevice));
        const auto& ext = *slot.extended;
        const auto index_size = g.idx_key_dim * sizeof(float);
        auto* spare = slot.idx_pooled + (end / g.idx_block) * g.idx_key_dim;
        const int32_t block = int32_t(end / g.idx_block);
        cuda_check(cudaMemset(ext.verify_dead, 0x36, index_size));
        cuda_check(cudaMemcpy(ext.verify_block_pos, &block, sizeof(block), cudaMemcpyHostToDevice));
        for (int keep : {0, 1, 2}) {
            if (keep == 2) check(conversation_kv_copy(st, slot, g, end, true, error),
                                 "reuse a slot after partial acceptance");
            cuda_check(cudaMemset(spare, 0, index_size));
            cuda_check(cudaMemset(slot.idx_dead, 0, index_size));
            cuda_check(cudaMemset(slot.idx_block_pos, 0, sizeof(block)));
            cuda_check(kv_ext_restore_slot_indexer(slot.idx_dead, slot.idx_pooled, slot.idx_block_pos,
                ext.verify_dead, ext.verify_block_pos, g.idx_key_dim, ext.desc, nullptr));
            std::vector<uint8_t> restored(2 * index_size);
            int32_t restored_block = -1;
            cuda_check(cudaMemcpy(restored.data(), spare, index_size, cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(restored.data() + index_size, slot.idx_dead, index_size, cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(&restored_block, slot.idx_block_pos, sizeof(block), cudaMemcpyDeviceToHost));
            check(restored_block == block && std::all_of(restored.begin(), restored.end(),
                  [](uint8_t byte) { return byte == 0x36; }), "restore the spare, dead key and indexer position");
            const int32_t decision[3]{keep, keep - 1, keep ? int(end) : -1};
            cuda_check(cudaMemcpy(verdict, decision, sizeof(decision), cudaMemcpyHostToDevice));
            check(qsa_extended_prepare(slot, values, values, slot.step, 2, nullptr) &&
                  qsa_extended_commit(slot, verdict + 2, 2, nullptr, verdict),
                  "batch slot prepares two rows and commits its own verdict");
            KvExtState local{}, source{};
            cuda_check(cudaMemcpy(&local, slot.extended->binding.state, sizeof(local), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(&source, d.state, sizeof(source), cudaMemcpyDeviceToHost));
            check(!local.status && local.committed_end == end + keep && local.pending_end == end + keep &&
                  !source.status && source.committed_end == end && source.pending_end == end,
                  "slot verdicts leave the source frontier unchanged");
        }
        check(conversation_kv_save(copy, st, g, end, true, error) && equal(copy, saved),
              "slot writes leave the source K/V byte-exact");
        cuda_check(cudaFree(values));
        cuda_check(cudaFree(verdict));
        check(qsa_discard_unpublished(slot, &st, g, capacity), "release scratch slot backing");
        cuda_check(cudaFree(storage));
    }
    QsaState legacy;
    check(!conversation_kv_copy(st, legacy, g, end, true, error) &&
          error.find("unsupported for extended KV") != std::string::npos,
          "direct K/V copy refuses an extended source before touching its planes");
    check(!conversation_kv_copy(legacy, st, g, end, true, error) &&
          error.find("unsupported for extended KV") != std::string::npos,
          "direct K/V copy refuses an extended destination before touching its planes");
    uint64_t fingerprint = 0;
    check(!conversation_kv_verify(saved, legacy, g, end, true, fingerprint, error) &&
          error.find("unsupported for extended KV") != std::string::npos,
          "legacy K/V verification refuses an extended image");
    check(!conversation_kv_verify(ConversationKv{}, st, g, end, true, fingerprint, error) &&
          error.find("unsupported for extended KV") != std::string::npos,
          "legacy K/V verification refuses an extended state");
    ExtendedKvView view;
    check(view.bind(saved, end) && view.metadata.valid_from == from, "extended exact history is chronological and bounded");
    SessionState owner{};
    owner.qsa_states = &st;
    owner.qsa_alloc = owner.owned_qsa_count = 1;
    KvRewindBounds bounds;
    check(bounds.collect(owner, error) && bounds.available(end) && bounds.available(prefix_end) &&
          !bounds.available(end - 165) && !bounds.available(end + 1), "cached rewind bounds match the retained history");
    std::array<uint8_t, 65536> scratch;
    auto kv_hash = [&] {
        uint64_t hash = 0;
        check(kv_ext_snapshot_hash(st, g, end, scratch, hash, error), "hash logical K/V planes");
        return hash;
    };
    const auto original_hash = kv_hash();
    if (k_bits != v_bits) {
        auto reversed = saved;
        auto meta = view.metadata;
        meta.format = static_cast<uint32_t>(kv_ext_kvarn_format_for_pair(v_bits, k_bits));
        std::swap(meta.k_body, meta.v_body);
        std::swap(reversed.k, reversed.v);
        check(reversed.k_scale.visit(0, sizeof(meta), [&](uint8_t* bytes, size_t n, size_t at) {
            std::memcpy(bytes, reinterpret_cast<const uint8_t*>(&meta) + at, n);
            return true;
        }), "reverse the snapshot widths");
        ExtendedKvView other;
        check(other.bind(reversed, end) && !conversation_kv_restore(reversed, st, g, end, true, error) &&
              error.find("image policy differs") != std::string::npos &&
              !conversation_kv_restore_prefix(reversed, st, g, end, prefix_end, true, error) &&
              error.find("image policy differs") != std::string::npos && kv_hash() == original_hash,
              "a valid reversed pair cannot replace full or prefix state");
    }
    // The next free slot and the first live slot lie on opposite sides of a
    // ring wrap in the grouped fixture. Only the live slot changes the hash.
    if (end - from < x.layout.ring_capacity) {
        cuda_check(cudaMemset(d.v_ring + (end & d.ring_mask) * 512, 0x21, 2));
        cuda_check(cudaDeviceSynchronize());
        check(kv_hash() == original_hash, "recycled exact storage is outside the state hash");
    }
    cuda_check(cudaMemset(d.k_ring + (from & d.ring_mask) * 512, 0x22, 2));
    cuda_check(cudaDeviceSynchronize());
    check(kv_hash() != original_hash, "a retained exact row changes the state hash");
    size_t reused = 0;
    auto incremental = saved;
    check(conversation_kv_save(incremental, st, g, end, true, error, prefix_end, &reused) &&
          reused > saved.pooled.size() && conversation_kv_save(restored, st, g, end, true, error) &&
          equal(incremental, restored) && !equal(saved, restored),
          "incremental capture keeps body prefixes and refreshes exact rows");
    for (size_t part : {2u, 3u}) {
        const auto [b, offset] = view.part(incremental, part);
        check(b->visit(offset, 2, [](uint8_t* p, size_t n, size_t) {
            std::memset(p, 0xff, n);
            return true;
        }), "write nonfinite retained row");
        check(!conversation_kv_validate(incremental, st, g, end, true, error) &&
              !conversation_kv_restore(incremental, st, g, end, true, error) &&
              !conversation_kv_restore_prefix(incremental, st, g, end, prefix_end, true, error) &&
              error.find("nonfinite exact row") != std::string::npos, "refuse nonfinite RAM rows for full and prefix restore");
        incremental = saved;
    }
    qsa_state_zero(st, g, nullptr);
    cuda_check(cudaDeviceSynchronize());
    // A reset need not erase inaccessible data. Overwrite the previous image
    // so the byte comparison exercises every restored plane.
    cuda_check(cudaMemset(d.k_ring, 0, x.layout.ring_bytes / 2));
    cuda_check(cudaMemset(d.v_ring, 0, x.layout.ring_bytes / 2));
    if (records) {
        cuda_check(cudaMemset(d.k_records, 0, x.layout.k_plane_bytes));
        cuda_check(cudaMemset(d.v_records, 0, x.layout.v_plane_bytes));
    } else {
        if (st.k_q4) cuda_check(cudaMemset(st.k_q4, 0x3d, uint64_t(st.n_pages) * 4 * 288));
        if (st.v_q4) cuda_check(cudaMemset(st.v_q4, 0x3e, uint64_t(st.n_pages) * 4 * 288));
        if (st.k_q) cuda_check(cudaMemset(st.k_q, 0x3d, uint64_t(st.n_pages) * 4 * 512));
        if (st.v_q) cuda_check(cudaMemset(st.v_q, 0x3e, uint64_t(st.n_pages) * 4 * 512));
        if (st.k_scale) cuda_check(cudaMemset(st.k_scale, 0x3d, uint64_t(st.n_pages) * 4 * 16));
        if (st.v_scale) cuda_check(cudaMemset(st.v_scale, 0x3e, uint64_t(st.n_pages) * 4 * 16));
    }
    cuda_check(cudaDeviceSynchronize());
    if (stream) {
        cuda_check(cudaMemset(st.page_table, 0, 4));
        cuda_check(cudaMemset(x.cache.valid, 1, 4));
    }
    check(conversation_kv_restore(saved, st, g, end, true, error), "extended K/V restore");
    if (stream) {
        int32_t page = 0, tag = 1;
        cuda_check(cudaMemcpy(&page, st.page_table, 4, cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(&tag, x.cache.valid, 4, cudaMemcpyDeviceToHost));
        check(page == -1 && !tag, "restore invalidates stale code and affine cache entries");
    }
    check(kv_hash() == original_hash, "restore reproduces the logical K/V hash across epochs");
    check(conversation_kv_save(restored, st, g, end, true, error) && equal(saved, restored),
          "extended K/V round trip is byte exact");
    check(!conversation_kv_can_restore_prefix(saved, end - 165), "extended K/V cannot invent recycled originals");
    check(!conversation_kv_restore_prefix(saved, st, g, end, end - 165, true, error), "recycled prefix refused before restore");
    check(conversation_kv_can_restore_prefix(saved, prefix_end), "nearby prefix has exact originals");
    check(conversation_kv_restore_prefix(saved, st, g, end, prefix_end, true, error), "extended prefix restore across a seal");
    KvExtState prefix{};
    cuda_check(cudaMemcpy(&prefix, d.state, sizeof(prefix), cudaMemcpyDeviceToHost));
    check(prefix.committed_end == prefix_end && prefix.sealed_until ==
          kv_ext_sealed_until(prefix_end, d.tail_tokens, group) && prefix.status == 0,
          "extended prefix publishes the prefix frontier");
    check(conversation_kv_save(incremental, st, g, prefix_end, true, error, prefix_end) &&
          conversation_kv_save(restored, st, g, prefix_end, true, error) && equal(incremental, restored),
          "reused planes shrink across a group or partial page");
    check(conversation_kv_restore(saved, st, g, end, true, error) &&
          conversation_kv_save(incremental, st, g, end, true, error, prefix_end) && equal(incremental, saved),
          "reused planes grow without leaving scales at stale offsets");
    check(conversation_kv_restore_prefix(saved, st, g, end, prefix_end, true, error),
          "resume the prefix before provisional sealing");
    void* projected = nullptr;
    cuda_check(cudaMalloc(&projected, window_rows * 512 * sizeof(float)));
    cuda_check(cudaMemset(projected, 0, window_rows * 512 * sizeof(float)));
    const int32_t step[kStepCount]{(int32_t) prefix_end, (int32_t) prefix_end + 1, (int32_t) prefix_end / 4, 0};
    cuda_check(cudaMemcpy(st.step, step, sizeof(step), cudaMemcpyHostToDevice));
    cuda_check(cudaDeviceSynchronize());
    const auto* rows = static_cast<const float*>(projected);
    check(qsa_extended_prepare(st, rows, rows, st.step, window_rows, nullptr), "prepare the widest speculative window");
    cuda_check(cudaDeviceSynchronize());
    KvExtState pending{};
    cuda_check(cudaMemcpy(&pending, d.state, sizeof(pending), cudaMemcpyDeviceToHost));
    check(pending.committed_end == prefix.committed_end && pending.sealed_until == prefix.sealed_until &&
          pending.pending_end == prefix_end + window_rows && pending.pending_sealed_until ==
              kv_ext_sealed_until(prefix_end + window_rows, d.tail_tokens, group) && pending.status == 0,
          "verification exposes the provisional seal without committing");
    check(qsa_extended_commit(st, st.step, 0, nullptr), "zero-row commit");
    cuda_check(cudaDeviceSynchronize());
    KvExtState aborted{};
    cuda_check(cudaMemcpy(&aborted, d.state, sizeof(aborted), cudaMemcpyDeviceToHost));
    check(aborted.committed_end == prefix.committed_end && aborted.sealed_until == prefix.sealed_until,
          "zero-row commit leaves the frontier untouched");
    if (stream) {
        // A rejected provisional seal may leave bytes in backing, but
        // replay must rewrite them and count both mapped host stores.
        const auto offset = (prefix.sealed_until / group) * x.layout.k_group_bytes;
        const auto groups = (pending.pending_sealed_until - prefix.sealed_until) / group;
        const auto bytes = groups * x.layout.k_group_bytes;
        const auto vbytes = groups * x.layout.v_group_bytes;
        check(bytes > 0, "the streamed test window crosses a seal");
        std::vector<uint8_t> before(bytes), after(bytes);
        auto* mapped = static_cast<uint8_t*>(d.k_records) + offset;
        const auto voffset = (prefix.sealed_until / group) * x.layout.v_group_bytes;
        auto* vmapped = static_cast<uint8_t*>(d.v_records) + voffset;
        std::vector<uint8_t> vbefore(vbytes), vafter(vbytes);
        cuda_check(cudaMemcpy(vbefore.data(), vmapped, vbytes, cudaMemcpyDefault));
        cuda_check(cudaMemset(vmapped, 0xfe, vbytes));
        cuda_check(cudaMemcpy(before.data(), mapped, bytes, cudaMemcpyDefault));
        cuda_check(cudaMemset(mapped, 0xfe, bytes));
        check(qsa_extended_prepare(st, rows, rows, st.step, window_rows, nullptr), "replay the rejected seal");
        cuda_check(cudaDeviceSynchronize());
        cuda_check(cudaMemcpy(after.data(), mapped, bytes, cudaMemcpyDefault));
        KvarnTraffic traffic{};
        cuda_check(cudaMemcpy(&traffic, x.cache.traffic, sizeof(traffic), cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(vafter.data(), vmapped, vbytes, cudaMemcpyDefault));
        check(before == after && vbefore == vafter && traffic.writeback == 2 * (bytes + vbytes),
              "replay regenerates the provisional group and charges both planes twice");
    }
    if (records) {
        // Front stage A commits two rows across a seal. B can now cache
        // the seal and overwrite A's per-layer scratch before rejection.
        KvExtPipelineJournal* journal = nullptr;
        cuda_check(cudaMalloc(&journal, sizeof(*journal)));
        const KvExtPipelineLayer layer{x.desc, x.k_current, x.v_current, x.verify_dead, x.verify_block_pos,
                                       x.cache.pages, st.map.slot_block, x.cache.valid};
        cuda_check(cudaMemset(x.verify_dead, 0, g.idx_key_dim * sizeof(float)));
        cuda_check(cudaMemset(x.verify_block_pos, 0, sizeof(int32_t)));
        check(qsa_extended_prepare(st, rows, rows, st.step, 2, nullptr), "prepare pipeline seal boundary");
        cuda_check(kv_ext_pipeline_checkpoint(layer, journal, prefix_end, 2, false, nullptr));
        check(qsa_extended_commit(st, st.step, 2, nullptr), "speculative pipeline commit");
        const unsigned page = prefix.sealed_until / kKvExtPageCells;
        if (stream) {
            const int slot = 0, logical = (int) page;
            cuda_check(cudaMemcpy(x.cache.pages + page, &slot, sizeof(slot), cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(st.map.slot_block, &logical, sizeof(logical), cudaMemcpyHostToDevice));
            cuda_check(cudaMemset(x.cache.valid + prefix.sealed_until / group, 1, sizeof(uint32_t)));
        }
        cuda_check(cudaMemset(x.k_current, 1, 2 * 512 * sizeof(uint16_t)));
        cuda_check(cudaMemset(x.verify_dead, 1, g.idx_key_dim * sizeof(float)));
        cuda_check(kv_ext_pipeline_checkpoint(layer, journal, prefix_end, 2, true, nullptr));
        KvExtState back{};
        cuda_check(cudaMemcpy(&back, d.state, sizeof(back), cudaMemcpyDeviceToHost));
        check(!back.status && back.committed_end == prefix_end && back.sealed_until == prefix.sealed_until &&
              back.pending_end == prefix_end + 2 && back.epoch > pending.epoch,
              "pipeline undo restores the original frontier under a fresh epoch");
        uint16_t first = 1;
        uint32_t dead = 1;
        cuda_check(cudaMemcpy(&first, x.k_current, sizeof(first), cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(&dead, x.verify_dead, sizeof(dead), cudaMemcpyDeviceToHost));
        check(!first && !dead, "pipeline undo restores the proposed row and indexer checkpoint");
        if (stream) {
            int slot = 0, logical = 0;
            uint32_t valid = 1;
            cuda_check(cudaMemcpy(&slot, x.cache.pages + page, sizeof(slot), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(&logical, st.map.slot_block, sizeof(logical), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(&valid, x.cache.valid + prefix.sealed_until / group, sizeof(valid), cudaMemcpyDeviceToHost));
            check(slot == -1 && logical == -1 && !valid, "pipeline undo invalidates both page directions and affine data");
        }
        cuda_check(cudaFree(journal));
        check(qsa_extended_prepare(st, rows, rows, st.step, window_rows, nullptr), "reprepare widest window after undo");
    }
    int32_t* accepted_rows = nullptr;
    cuda_check(cudaMalloc(&accepted_rows, sizeof(*accepted_rows)));
    const int32_t one = 1;
    cuda_check(cudaMemcpy(accepted_rows, &one, sizeof(one), cudaMemcpyHostToDevice));
    check(qsa_extended_commit(st, st.step, window_rows, nullptr, accepted_rows),
          "accept only the first row of the widest speculative window");
    cuda_check(cudaFree(accepted_rows));
    cuda_check(cudaDeviceSynchronize());
    KvExtState accepted{};
    cuda_check(cudaMemcpy(&accepted, d.state, sizeof(accepted), cudaMemcpyDeviceToHost));
    check(accepted.committed_end == prefix_end + 1 && accepted.sealed_until == prefix.sealed_until && !accepted.status,
          "rejected row cannot publish the provisional seal");
    // Simulate a rejected window replacing the partial block's pooled key.
    const auto shape = qsa_shapes(g);
    float* pooled = st.idx_pooled + (prefix_end / shape.idx_block) * g.idx_key_dim;
    const size_t index_bytes = g.idx_key_dim * sizeof(float);
    cuda_check(cudaMemset(x.verify_dead, 0x3f, index_bytes));
    cuda_check(cudaMemset(pooled, 0, index_bytes));
    cuda_check(cudaMemset(pooled + g.idx_key_dim, 0x01, index_bytes));
    check(qsa_extended_restore_indexer(st, g, prefix_end, nullptr), "restore the cancelled window's indexer");
    std::vector<uint8_t> restored_pool(2 * index_bytes);
    cuda_check(cudaMemcpy(restored_pool.data(), pooled, restored_pool.size(), cudaMemcpyDeviceToHost));
    check(std::all_of(restored_pool.begin(), restored_pool.begin() + index_bytes, [](uint8_t b) { return b == 0x3f; }) &&
          std::all_of(restored_pool.begin() + index_bytes, restored_pool.end(), [](uint8_t b) { return b == 0x01; }),
          "cancel restores only the committed partial block's pooled key");

    if (format == KvExtFormat::Kvarn4) cancel_one_row_indexer(st, g);

    const float nonfinite = std::numeric_limits<float>::infinity();
    cuda_check(cudaMemcpy(projected, &nonfinite, sizeof(nonfinite), cudaMemcpyHostToDevice));
    const int32_t next_step[kStepCount]{(int32_t) prefix_end + 1, (int32_t) prefix_end + 2, ((int32_t) prefix_end + 2) / 4, 0};
    cuda_check(cudaMemcpy(st.step, next_step, sizeof(next_step), cudaMemcpyHostToDevice));
    check(qsa_extended_prepare(st, rows, rows, st.step, 1, nullptr) &&
          qsa_extended_commit(st, st.step, 1, nullptr) && qsa_extended_copy_status(st, nullptr),
          "queue extended KV status readback for a nonfinite row");
    cuda_check(cudaDeviceSynchronize());
    SessionState session{};
    session.qsa_states = &st;
    session.qsa_alloc = session.owned_qsa_count = 1;
    check(!session_extended_kv_ok(session, error), "nonfinite extended KV fails at the host completion boundary");
    KvRewindBounds bad;
    check(!bad.collect(session, error) && error.find("asynchronous error") != std::string::npos,
          "a sticky failure cannot be downgraded to a replay from zero");
    KvExtState failed{};
    cuda_check(cudaMemcpy(&failed, d.state, sizeof(failed), cudaMemcpyDeviceToHost));
    check(failed.committed_end == accepted.committed_end && failed.status == (uint32_t) KvExtStatus::NonFinite,
          "nonfinite extended KV cannot advance the frontier");
    cuda_check(cudaFree(projected));
    check(qsa_discard_unpublished(st, nullptr, g, capacity), "release scratch target backing");
    cuda_check(cudaFree(arena));
    qsa_set_kv_extended({});
    qsa_set_kv_resident(0);
    qsa_set_kv_q4(false);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    kv_set_fp8(false);
}
#endif

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
#if defined(STRATA_HAS_KV_EXT)
    extended_kv_capability();
    extended_kv_zero_qsa_stage();
#ifdef STRATA_WITH_LOOP
    extended_loop_roundtrip();
#endif
    for (uint32_t bits = 2; bits <= 8; ++bits) extended_kv_roundtrip(kv_ext_kvarn_format_for_bits(bits));
    for (auto [k, v] : {std::pair{6u, 4u}, std::pair{7u, 5u}, std::pair{8u, 6u}, std::pair{4u, 6u},
                        std::pair{8u, 2u}, std::pair{2u, 8u}}) {
        if (!kv_ext_kvarn_pair_compiled(k, v)) continue;
        for (uint32_t tail : {0u, 128u}) extended_kv_roundtrip(kv_ext_kvarn_format_for_pair(k, v), tail);
        extended_kv_roundtrip(kv_ext_kvarn_format_for_pair(k, v), 128, true);
    }
    extended_kv_roundtrip(KvExtFormat::Kvarn4, 128, true);
    for (auto format : {KvExtFormat::Q4_0, KvExtFormat::Int8, KvExtFormat::Fp8, KvExtFormat::K8V4})
        extended_kv_roundtrip(format);
#endif
    for (int fmt : std::array<int,4>{kKvF16,kKvInt8,kKvQ4,3}) for (int mode : {0,1,2}) {
        if (fmt==3 && mode!=0) continue;
        Fixture f(fmt,mode);
        if (fmt==3) {
            std::string err;
            ConversationKv invalid;
            for (int unsupported : {1,2}) {
                f.state.kv_mode=unsupported;
                check(conversation_kv_bytes(f.state,f.g,9,true)==0,"hybrid streaming/ring rejected without block-mover abort");
                check(!conversation_kv_save(invalid,f.state,f.g,9,true,err),"hybrid streaming/ring capture fails closed");
            }
            f.state.kv_mode=0;
        }
        {
            std::string err;
            ConversationKv invalid;
            for (const int64_t bad : {-1LL, 97LL, (long long) std::numeric_limits<int64_t>::max()}) {
                check(!conversation_kv_save(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid save extent before allocation");
                check(!conversation_kv_restore(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid restore extent before copying");
                check(conversation_kv_bytes(f.state,f.g,bad,mode!=2)==0,"invalid extent cannot overflow byte estimate");
            }
        }
        for (int64_t upto : {0,1,3,4,5,63,64,65,96}) {
            const bool index=mode!=2;
            std::string err;
            f.fill(13);
            ConversationKv a,b,restored;
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(a,f.state,f.g,upto,index,err),"save A");
            check(a.bytes()==conversation_kv_bytes(f.state,f.g,upto,index),"size estimate equals snapshot payload");
            f.fill(177);
            check(conversation_kv_save(b,f.state,f.g,upto,index,err),"save B");
            check(upto==0 || !equal(a,b),"fixture changes state");
            check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"restore A over B");
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(restored,f.state,f.g,upto,index,err),"read back restored A");
            check(equal(a,restored),"A/B/A byte-exact K/V and indexer state");
            uint64_t fingerprint = 0;
            check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"verify restored authoritative and resident bytes without rewriting them");
            {
                // disk save streams the same bytes as a captured image, without the host copy
                SessionKvSource src;
                check(conversation_kv_source(src,f.state,f.g,upto,index,err),"K/V source for a disk save");
                check(src.format==a.format && src.cells==a.cells && src.heads==a.heads && src.head_dim==a.head_dim &&
                      src.page_size==a.page_size && src.pooled_rows==a.pooled_rows && src.idx_dim==a.idx_dim,
                      "K/V source metadata equals the captured image");
                const std::array<const ConversationBuffer*,5> parts={&a.k,&a.v,&a.k_scale,&a.v_scale,&a.pooled};
                for (size_t i=0;i<5;++i) {
                    check(src.sizes[i]==parts[i]->size(),"K/V source part size");
                    std::vector<uint8_t> got(src.sizes[i]), want(src.sizes[i]);
                    const size_t half=src.sizes[i]/2;   // two reads: offsets are honoured
                    check(src.read(i,0,got.data(),half) && src.read(i,half,got.data()+half,src.sizes[i]-half),
                          "K/V source reads");
                    check(parts[i]->read(want.data(),0,want.size()) && got==want,"K/V source bytes equal the image");
                }
                SessionKvSource none;
                check(!conversation_kv_source(none,f.state,f.g,-1,index,err),"K/V source rejects an invalid extent");
            }
            if (mode==1) {
                std::vector<int32_t> table((size_t)f.state.n_pages);
                cuda_check(cudaMemcpy(table.data(),f.state.page_table,table.size()*4,cudaMemcpyDeviceToHost));
                check(std::all_of(table.begin(),table.end(),[](int32_t x){return x==-1;}),"stale VRAM pages invalidated");
            }
            if (mode==2 && upto>0) {
                const auto s=qsa_real_shapes();
                const int64_t b1=(upto+s.page_size-1)/s.page_size,b0=std::max<int64_t>(0,b1-f.state.n_slots);
                const size_t block=kv_block_bytes(s,fmt)/2;
                // Codes and scales are separate in INT8; check code bytes here.
                const size_t code_block=fmt==kKvInt8 ? s.page_size*s.n_head_kv*s.head_dim : block;
                const void* slots=fmt==kKvQ4?(void*)f.state.k_q4:fmt==kKvInt8?(void*)f.state.k_q:(void*)f.state.k_pool;
                std::vector<uint8_t> got(code_block);
                for (int64_t page=b0;page<b1;++page) {
                    cuda_check(cudaMemcpy(got.data(),(const uint8_t*)slots+(page%f.state.n_slots)*code_block,code_block,cudaMemcpyDeviceToHost));
                    std::vector<uint8_t> expected(code_block);
                    check(a.k.read(expected.data(), page*code_block, code_block),"read segmented expected draft page");
                    check(got == expected,"draft ring contains restored pages");
                }
            }
            auto bad=a; bad.head_dim++;
            check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject incompatible geometry");
            if (fmt==kKvInt8) {
                // #293: INT8 K/V saved through the Hadamard rotation (STRATA_KV_ROT=1) never restores into a state
                // without it, nor the reverse
                f.state.kv_rot=true;
                ConversationKv rotated;
                check(conversation_kv_save(rotated,f.state,f.g,upto,index,err),"save rotated INT8");
                check(!conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image into a rotated state rejected");
                f.state.kv_rot=false;
                check(!conversation_kv_restore(rotated,f.state,f.g,upto,index,err),"rotated image into an unrotated state rejected");
                check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image still restores");
            }
            if (!a.k.empty()) {
                bad=a; bad.k.pop_back();
                check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject malformed payload");
            }
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!std::getenv("STRATA_PARK_ASYNC") && !std::getenv("STRATA_CKPT_ASYNC") &&
        !std::getenv("STRATA_SNAPSHOT_VERIFY") && !std::getenv("STRATA_SNAPSHOT_FULL_CAPTURE") &&
        !std::getenv("STRATA_CKPT_REREAD"))
        for (int fmt : {kKvF16,kKvInt8,kKvQ4})
            for (const auto& lengths : std::array<std::array<size_t,2>,3>{{{65,65},{81,37},{37,81}}})
                full_swap(fmt,lengths[0],lengths[1]);
#endif
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1}) for (int experts : {256,512})
        full_session(fmt,mode,experts);
    for (int experts : {256,512}) full_session(3,0,experts);
    std::printf("conversation_snapshot_test: %d checks passed\n",checks);
}
