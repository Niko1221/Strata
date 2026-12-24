#include "strata/core/reserve_placement.hpp"
#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>
using strata::core::ReservePlacement;
using Map = std::vector<int32_t>;
static constexpr int32_t absent = -1;

static void simulate(const Map& target, Map live, int lo, int top, int capacity, int fail) {
    ReservePlacement snapshot;
    assert(snapshot.save(target, lo, top, capacity));
    assert(snapshot.save(live,lo,top,capacity));
    assert(snapshot.slots == target);
    assert(snapshot.matches(live.size(), lo, top, capacity));
    assert(!snapshot.matches(live.size(), lo-1, top, capacity));
    assert(!snapshot.matches(live.size(), lo, top, capacity+1));
    assert(!snapshot.matches(live.size()-1, lo, top, capacity));
    Map device(capacity, absent);
    auto* address=live.data();
    int expected=0;
    for (size_t i=0; i<live.size(); ++i) {
        if (live[i]>=0) device[live[i]]=static_cast<int>(i);
        if (target[i]>=0 && target[i]!=live[i]) ++expected;
    }
    int copies=0, syncs=0, pubs=0;
    auto verify=[&] {
        assert(live.data()==address);
        for (size_t i=0; i<live.size(); ++i)
            if (live[i]>=0) assert(device[live[i]]==static_cast<int>(i));
    };
    auto copy=[&](size_t i,int slot) {
        assert(pubs==1 && syncs==0);
        assert(slot>=0 && slot<capacity && (slot<lo || slot>=top));
        if (++copies==2 && fail==1) return false;
        device[slot]=static_cast<int>(i);
        return true;
    };
    auto sync=[&]{ ++syncs; return fail!=2; };
    auto publish=[&]{ verify(); return ++pubs!=1 || fail!=3; };
    bool ok=snapshot.restore(live,absent,copy,sync,publish);
    verify();
    assert(ok==(fail==0));
    if (ok) assert(live==target && copies==expected && pubs==2 && syncs==1);
    else assert(pubs==1 && syncs==(fail==3 ? 0 : 1));
}
int main() {
    ReservePlacement v;
    assert(!v.save({0,0,-1},2,2,2));
    assert(!v.save({0,1,-1},1,2,2));
    assert(!v.save({0,2,-1},2,2,2));
    assert(!v.save({0,-1,-1},2,2,2));
    for (int fail=0;fail<4;++fail)
        simulate({0,1,2,4,-1},{1,0,-1,-1,4},3,4,5,fail);
    simulate({0,1,-1},{0,1,-1},2,2,2,0);
    std::mt19937 rng(2399);
    Map a(10240,absent);
    for(int i=0;i<9857;++i) if(i<8049 || i>=8972) a[i]=i;
    for(int i=0;i<100;++i) {
        std::shuffle(a.begin(),a.end(),rng);
        auto b=a;
        for(auto& slot:b) if(slot>=4522 && slot<8049) slot=absent;
        std::shuffle(b.begin(),b.end(),rng);
        simulate(a,b,8049,8972,9857,0);
    }
    std::puts("OK: bad maps, cycle, no-op, failures, repeated reserve, 100 synthetic 10240-ID restores");
    // A small live blob must sometimes give up the only large slot.
    {
        ReservePlacement a;
        assert(a.save({0,1,3,-1},2,3,4));
        const Map in={1,-1,3,0};
        const int cap[]={1,3,0,1};
        assert(a.reuse_live(in,[](size_t i){return i==1 ? 3 : 1;},[&](int s){return uint64_t(cap[s]);}));
        assert((a.slots==Map{0,1,3,-1}));
        assert(!a.reuse_live({0,0,3,-1},[](size_t){return 1;},[&](int s){return uint64_t(cap[s]);}));
        assert(!a.reuse_live({2,0,3,-1},[](size_t){return 1;},[&](int s){return uint64_t(cap[s]);}));
    }
    // Equal-sized snapshot: all still wanted owners stay exactly where they are.
    for (int rep=0; rep<50; ++rep) {
        std::shuffle(a.begin(),a.end(),rng);
        auto live=a;
        for(auto& s:live) if(s>=4522 && s<8049) s=-1;
        std::shuffle(live.begin(),live.end(),rng);
        ReservePlacement plan;
        assert(plan.save(a,8049,8972,9857));
        assert(plan.reuse_live(live,[](size_t){return 64;},[](int){return uint64_t(64);}));
        for(size_t j=0;j<a.size();++j) {
            assert((plan.slots[j]>=0)==(a[j]>=0));
            if(live[j]>=0 && a[j]>=0) assert(plan.slots[j]==live[j]);
        }
        simulate(plan.slots,live,8049,8972,9857,0);
    }
    for (int rep=0;rep<200;++rep) {
        Map old={0,1,2,5,6,7,8,9,-1,-1,-1};
        int cap[10],w[11];
        for(int& n:cap)n=1+rng()%5;
        std::shuffle(old.begin(),old.end(),rng);
        auto now=old;
        std::shuffle(now.begin(),now.end(),rng);
        for(size_t j=0;j<old.size();++j) {
            w[j]=old[j]<0 ? 1 : 1+rng()%cap[old[j]];
            if(now[j]>=0 && (now[j]==2 || w[j]>cap[now[j]])) now[j]=-1;
        }
        ReservePlacement plan;
        assert(plan.save(old,3,5,10));
        assert(plan.reuse_live(now,[&](size_t i){return w[i];},[&](int s){return uint64_t(cap[s]);}));
        for(size_t j=0;j<old.size();++j) {
            assert((plan.slots[j]>=0)==(old[j]>=0));
            if(plan.slots[j]>=0) assert(w[j]<=cap[plan.slots[j]]);
        }
        simulate(plan.slots,now,3,5,10,0);
    }
    std::puts("OK: 50 partial maps, 200 mixed-size maps, displacement and invalid live slots");
}
