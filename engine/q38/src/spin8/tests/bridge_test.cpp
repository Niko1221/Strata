#include "spin8/attention_v2.h"
#include "spin8/g128.hpp"
#include <fstream>
#include <cstdio>
#include <vector>
using namespace spin8_g128;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failure at %d\n",__LINE__); return 1; } } while(false)
int main(int argc,char** argv) {
    Bank bank{};
    for(auto& frame:bank) for(int i=0;i<8;++i) frame[9*i]=1;
    Group g{};
    CHECK(!decode(g,bank));
    g.scale_bits=0x3c00; g.words.fill(65498);
    CHECK(!decode(g,bank));
    g.scale_bits=0xbc00; g.words.fill(65535);
    auto row=decode(g,bank);
    CHECK(row && std::abs((*row)[0]-1.5*std::sqrt(128.))<1e-5 && (*row)[1]==0);
    if(argc==2) {
        std::ifstream in(argv[1],std::ios::binary);
        std::vector<Group> groups(8190);
        CHECK(in.read(reinterpret_cast<char*>(&bank),sizeof bank));
        CHECK(in.read(reinterpret_cast<char*>(groups.data()),sizeof(Group)*groups.size()));
        double worst=0;
        for(const auto& group:groups) {
            Row expected{};
            CHECK(in.read(reinterpret_cast<char*>(&expected),sizeof expected));
            auto got=decode(group,bank); CHECK(got);
            for(size_t j=0;j<128;++j) {
                double err=std::abs(double((*got)[j])-expected[j]);
                CHECK(err<1e-6); if(err>worst) worst=err;
            }
        }
        CHECK(in.peek()==EOF);
        std::printf("oracle groups=%zu max_abs=%g\n",groups.size(),worst);
    }
    double win[64]{},bin[8]{},wout[56]{},bout[7]{0.35};
    spin8_query_v3_controller* ctl=nullptr;
    CHECK(!spin8_query_v3_controller_create(3,8,win,sizeof win,bin,sizeof bin,wout,sizeof wout,bout,sizeof bout,&ctl));
    uint32_t map=0;
    spin8_attention_v2_config c{};
    c.abi_version=2; c.struct_bytes=sizeof c; c.semantics=1; c.dtype=SPIN8_F64;
    c.source_id=c.n_q_heads=c.n_kv_heads=c.d_v=1; c.d_qk=8;
    c.q_to_kv=&map; c.q_to_kv_bytes=sizeof map;
    spin8_attention_v2_plan* plan=nullptr;
    CHECK(!spin8_attention_v2_plan_create(&c,sizeof c,&plan));
    double q[8]{1}, rotated[8]{}, k[16]{1}, v[2]{1,0}, out=0;
    unsigned char mask[2]{1,1};
    spin8_attention_v2_request r{};
    r.abi_version=2; r.struct_bytes=sizeof r; r.position_stage=1;
    r.q_source_id=r.kv_source_id=r.n_query=1; r.n_key=2; r.scale=1;
    r.q={q,sizeof q,64,64,8}; r.k={k,sizeof k,64,64,8}; r.v={v,sizeof v,8,8,8};
    r.mask={mask,2,2,2,1}; r.output={&out,8,8,8,8};
    CHECK(!spin8_attention_v2_execute(plan,&r,sizeof r));
    const double baseline=out;
    CHECK(spin8_attention_v2_execute_query_v3(plan,&r,sizeof r,nullptr)==SPIN8_INVALID_ARGUMENT && out==baseline);
    CHECK(!spin8_attention_v2_execute_query_v3(plan,&r,sizeof r,ctl));
    const double actual=out; CHECK(std::abs(actual-baseline)>1e-5);
    CHECK(!spin8_query_v3_controller_apply(ctl,SPIN8_F64,q,sizeof q,8,rotated,sizeof rotated,8,1));
    r.q.data=rotated;
    CHECK(!spin8_attention_v2_execute(plan,&r,sizeof r) && out==actual);
    spin8_attention_v2_plan_free(plan); spin8_query_v3_controller_free(ctl);
}
