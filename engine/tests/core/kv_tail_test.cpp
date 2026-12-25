#include "strata/core/kv_tail.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <random>
#include <set>
using namespace strata::core;
constexpr uint64_t M = 1u << 20;
void validate(const std::vector<TailSpan>& spans, const std::vector<TailBlob>& blobs, uint64_t g,
              uint64_t guard, uint64_t keep, const TailPlan& plan) {
    if (plan.moves.empty()) { assert(!plan.safe_cells && !plan.bytes); return; }
    assert(plan.moves.size()==blobs.size() && plan.safe_cells >= keep);
    std::set<size_t> seen;
    std::vector<std::pair<uint64_t,uint64_t>> placed;
    for (auto m:plan.moves) {
        assert(seen.insert(m.id).second && m.address%tail_align==0);
        const auto room = (m.bytes+guard+tail_align-1)/tail_align*tail_align;
        assert(std::count_if(blobs.begin(),blobs.end(),[&](auto b){return b.id==m.id && b.bytes==m.bytes;})==1);
        assert(std::count_if(spans.begin(),spans.end(),[&](auto a){
            uint64_t protect = ((plan.safe_cells+a.cells-1)/a.cells*a.per_page+g-1)/g*g;
            return a.base+protect<=m.address && m.address+room<=a.base+a.mapped;})==1);
        placed.emplace_back(m.address,m.address+room);
        for (auto base:{M, uint64_t(1)<<48}) {
            uint64_t off=m.address-base;
            assert(base+off==m.address);
        }
    }
    std::sort(placed.begin(),placed.end());
    for (size_t j=1;j<placed.size();++j) assert(placed[j-1].second<=placed[j].first);
}
void reset_test() {
    // Unequal arrays, a payload straddling a chunk, untouched adjacent pools,
    // a gap and trailing padding. No writes may cross a chunk.
    std::vector<TailSpan> ps{{16*M,8*M,1024,4},{32*M,8*M,4096,8}};
    const uint64_t g=2*M;
    TailPlan p{{{3, M+77, 36*M}, {4, M+1, 21*M+tail_align}, {7, 100, 23*M}}, 8192,0};
    TailReset reset;
    assert(reset.prepare(p,ps,g,8192));
    assert(!active_tail_reset);
    {
        TailResetScope scope(&reset);
        assert(active_tail_reset==&reset);
        for (auto addr=16*M;addr<42*M;addr+=g) {
            std::vector<uint8_t> region(g,7);
            reset.clear_chunk(addr,g,[&](auto lo,auto n){
                assert(n>0 && lo>=addr && lo+n<=addr+g);
                std::fill_n(region.begin()+(lo-addr),n,0);
                return true;
            });
            for (size_t j=0;j<g;++j) {
                bool weight=false;
                for (auto m:p.moves) weight |= addr+j>=m.address && addr+j<m.address+m.bytes;
                assert(region[j]==(weight?7:0));
            }
        }
        assert(!reset.failed && reset.skipped==reset.expected && reset.expected==2*M+178);
        reset.clear_chunk(16*M,g,[](auto,auto){return false;});
        assert(reset.failed);
    }
    assert(!active_tail_reset);
    assert(!reset.prepare(p,ps,g,8193) && reset.ranges.empty());
    assert(!reset.prepare(p,ps,0,1));
    for (uint64_t address : {16*M,20*M+1,22*M,24*M,28*M,UINT64_MAX-tail_align+1}) {
        auto q=p;
        q.moves[2].address=address;
        q.moves[2].bytes=M;
        assert(!reset.prepare(q,ps,g,4));
    }
    ps[0].mapped=6*M;
    assert(!reset.prepare(p,ps,g,1));
}
int main() {
    reset_test();
    assert(!stale_tail(42,42) && stale_tail(42,43));
    // Two blob sizes from a 256K mixed-quant layout. No model or device needed.
    std::vector<TailBlob> req;
    for (size_t i = 0; i < 401; ++i) req.push_back({i, i < 316 ? 2301952ULL : 2580480ULL});
    std::vector<TailSpan> pools;
    for(size_t i=0;i<20;++i) pools.push_back({(i+1)*512*M,128*M,2048,4});
    auto r=plan_tail(pools,req,98304,2*M,4096);
    validate(pools,req,2*M,4096,98304,r);
    assert(r.moves.size()==401 && r.safe_cells>=163840 && r.bytes==923*M+M/2);
    assert(plan_tail(pools,req,167936,2*M,4096).moves.empty());
    assert(plan_tail(pools,req,262144,2*M,4096).moves.empty());
    assert(plan_tail(pools,req,0,0,4096).moves.empty());
    assert(plan_tail(pools,req,0,2*M,UINT64_MAX).moves.empty());
    pools[1]=pools[0]; assert(plan_tail(pools,req,1,2*M,4096).moves.empty());
    std::mt19937 rnd(411);
    size_t success=0;
    for(int round=0;round<5000;++round) {
        uint64_t g=4096ull << (rnd()%12);
        uint64_t guard=rnd()%8193, keep=rnd()%65536;
        req.clear();pools.clear();
        size_t n=rnd()%64+1, k=rnd()%20+1;
        for(size_t i=0;i<k;++i){
            uint64_t cells = 1ull<<(rnd()%6);
            pools.push_back({(i+1)*1024*M, (1+rnd()%80)*g, cells*(64+(rnd()%25)*64), cells});
        }
        for(size_t i=0;i<n;++i) req.push_back({i,1+rnd()%(5*M)});
        auto plan=plan_tail(pools,req,keep,g,guard);
        validate(pools,req,g,guard,keep,plan);
        TailReset mask;
        if (!plan.moves.empty() && plan.safe_cells) {
            assert(mask.prepare(plan,pools,g,keep));
            assert(!mask.prepare(plan,pools,g,plan.safe_cells+1));
        }
        success+=!plan.moves.empty();
    }
    assert(success>0 && success<5000);
}
