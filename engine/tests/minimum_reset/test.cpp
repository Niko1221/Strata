#include <strata/verification/minimum_reset.hpp>
#include <algorithm>
#include <cstdlib>
#include <string>
using namespace strata::verification;
using Table = std::vector<TestRow>;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failure line %d\n",__LINE__); std::abort(); } } while(false)
struct Path { unsigned count, last; };

// Independent oracle retains duplicate histories, not a compressed interval.
void exhaustive(unsigned n) {
    unsigned valid=0, pairs=0, ties=0;
    const unsigned total = 1u << (n*(n+1)/2);
    for (unsigned bits=0; bits<total; ++bits) {
        Table table;
        unsigned shift=0;
        for (unsigned t=0; t<n; ++t) {
            TestRow row(t+2,1);
            for (unsigned j=0; j<=t; ++j) row[j]=static_cast<std::uint8_t>((bits>>shift++)&1u);
            table.push_back(row);
        }
        const auto result=certify(table);
        std::vector<Path> live{{0,0}};
        Path g{};
        unsigned seen=0, equal=0;
        bool closed=true;
        for (unsigned t=0; t<n; ++t) {
            const auto& row=table[t];
            for (auto a:live) for (auto b:live)
                if (a.last<b.last && row[a.last] && !row[b.last]) closed=false;
            if (!closed) { CHECK(result.checked_rows==t); break; }
            std::vector<Path> next;
            unsigned first=t+1;
            for (auto p:live) {
                next.push_back({p.count+1,t+1});
                if (row[p.last]) { next.push_back(p); first=(std::min)(first,p.last); }
            }
            live.swap(next);
            if (result.status!=Status::minimum) continue;
            CHECK(result.minima.at(t)==first);
            const bool paid=std::binary_search(result.resets.begin(),result.resets.end(),t);
            CHECK(paid==!row[g.last]);
            if (paid) g={g.count+1,t+1};
            for (auto p:live) {
                CHECK(g.count<p.count || (g.count==p.count && g.last>=p.last));
                ++seen;
                if (g.count==p.count && g.last>p.last) ++equal;
            }
        }
        CHECK(result.status==(closed ? Status::minimum : Status::reachable_hole));
        if (closed) { ++valid; pairs+=seen; ties+=equal; CHECK(result.resets.size()==g.count); }
        else CHECK(result.resets.empty() && result.minima.empty());
    }
    constexpr unsigned counts[]={1,2,7,46,593}, comparisons[]={0,3,25,291,5937}, strict[]={0,0,1,15,296};
    CHECK(valid==counts[n] && pairs==comparisons[n] && ties==strict[n]);
    std::printf("%u %u %u %u %u\n",n,valid,total-valid,pairs,ties);
}

void counterexample() {
    constexpr int radius[]={3,0,2,0}, limit[]={3,2,0};
    Table table;
    for (unsigned t=0;t<3;++t) {
        TestRow row;
        for (unsigned j=0;j<=t+1;++j) row.push_back(2*radius[j]<2*limit[t]+1);
        table.push_back(row);
    }
    CHECK(certify(table).status==Status::reachable_hole);
    std::vector<std::string> feasible;
    for (unsigned mask=0;mask<=8;++mask) {
        std::string actions;
        unsigned last=0;
        for (unsigned t=0;t<3;++t) {
            const bool reset=mask==8 ? !table[t][last] : (mask & (4u>>t))!=0;
            if (reset) last=t+1;
            if (!table[t][last]) break;
            actions+=reset?'1':'0';
        }
        if (mask==8) CHECK(actions=="011");
        else if (actions.size()==3) feasible.push_back(actions);
    }
    CHECK(feasible==std::vector<std::string>({"011","100","101","111"}));
}
int main() {
    for (unsigned n=0;n<=4;++n) exhaustive(n);
    counterexample();
    CHECK(certify(Table{{}}).status==Status::malformed);
    CHECK(certify(Table{{1,1,1}}).status==Status::malformed);
    CHECK(certify(Table{{2,1}}).status==Status::malformed);
    CHECK(certify(Table{{1,0}}).status==Status::unsafe_reset);
    CHECK(certify(Table{{0,1},{1,0,1}}).status==Status::minimum);
    const ScoreBounds bad{-1,0}, neg{1,-1}, tie{0,0}, edge{6,3}, ok{7,3}, huge{INT64_MAX,INT64_MAX};
    CHECK(margin(nullptr)==Margin::unknown && margin(&bad)==Margin::unknown && margin(&neg)==Margin::unknown);
    CHECK(margin(&tie)==Margin::insufficient && margin(&edge)==Margin::insufficient);
    CHECK(margin(&ok)==Margin::separated && margin(&huge)==Margin::insufficient);
    observe_rollback(0,1,2); observe_rollback(1,1,2); observe_rollback(0,2,2);
    std::puts("PASS greedy 011 opt 100; boundaries");
}
