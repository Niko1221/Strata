#include "glimmer/weights/weights.hpp"
#include <iostream>
#include <cstring>
#include <bit>
#include <algorithm>
using namespace glimmer;
using namespace std;
static void require(bool v,const string& s){if(!v)throw runtime_error(s);}
static size_t compare(const uint8_t* a,const uint8_t* b,size_t n){
    if(!memcmp(a,b,n))return 0;
    size_t errors=0;
    for(size_t i=0;i<n;i++)errors+=popcount(unsigned(a[i]^b[i]));
    return errors;
}
static size_t test(Matrix m,Slice s){
    auto p=pack(m,s);
    auto l=p.layout;
    require(uintptr_t(p.codes.get())%128==0&&uintptr_t(p.params.get())%128==0,"alignment");
    require(l.phase==s.col%256&&l.groups()==(s.col+s.k-1)/256-s.col/256+1,"gs phase");
    auto r=inverse(p);
    size_t errors=0;
    for(int row=0;row<s.n;row++){
        size_t i=size_t(s.row+row)*m.k+s.col;
        errors+=compare(r.codes.data()+size_t(row)*s.k/2,m.codes+i/2,s.k/2);
        errors+=compare(r.scale.data()+size_t(row)*l.groups()*2,m.scale+2*(i/256),2*l.groups());
        errors+=compare(r.offset.data()+size_t(row)*l.groups()*2,m.offset+2*(i/256),2*l.groups());
        // Every K32 fragment must pick its original global group, including both half groups.
        for(int k=0;k<s.k;k+=32){
            size_t q=(i+k)/256;
            auto v=p.params.get()[l.param(row,k)];
            if(memcmp(&v.scale,m.scale+2*q,2)||memcmp(&v.offset,m.offset+2*q,2))
                throw runtime_error("wrong MMA fragment metadata");
        }
    }
    for(int row=s.n;row<l.tiles()*8;++row){
        for(int k=0;k<s.k;k+=2)require(!p.codes.get()[l.code(row,k)],"padding");
        for(int k=0;k<s.k;k+=32)require(!bit_cast<uint32_t>(p.params.get()[l.param(row,k)]),"padding meta");
    }
    return errors;
}
int main(int argc,char** argv)try{
    if(argc!=2)return 2;
    size_t matrices=0,values=0,bytes=0,bf=0,down=0,vocab=0,errors=0;
    for(bool draft:{true,false}){
        Weights w(filesystem::path(argv[1])/(draft?"packed-int4-assistant":"packed-int4"),draft);
        size_t b=0;
        for(auto& [name,t]:w.views())if(t.dtype=="BF16"){
            b++;
            for(size_t i=0;i<t.bytes;i+=2){
                uint16_t u; memcpy(&u,t.data+i,2);
                if((u&0x7f80)==0x7f80)throw runtime_error("nonfinite "+name);
            }
        }
        require(b==(draft?45:209)&&w.matrices().size()==(draft?36:418),"counts");
        bf+=b;
        for(auto& [key,m]:w.matrices()){
            auto diff=test(m,{0,m.n,0,m.k});
            if(key.ends_with("mlp.down_proj")){
                for(int r=0;r<4;++r){diff+=test(m,{0,m.n,4992*r,4992});++down;}
            }
            if(m.n==202048){
                for(int r=0;r<4;++r){diff+=test(m,{50512*r,50512,0,m.k});++vocab;}
                diff+=test(m,{m.n-13,13,0,m.k}); // deliberately ragged N8
                bool rejected=false;
                try{(void)pack(m,{0,1,1,32});}catch(const invalid_argument&){rejected=true;}
                require(rejected,"bad slice accepted");
            }
            ++matrices;values+=size_t(m.n)*m.k;bytes+=size_t(m.n)*m.k/256*132;errors+=diff;
            cout<<key<<" "<<m.n<<"x"<<m.k<<" diff_bits="<<diff<<"\n";
            require(!diff,key);
        }
        cout<<"loaded "<<(draft?"assistant":"target")<<" BF16="<<b<<" matrices="<<w.matrices().size()<<endl;
    }
    cout<<"PASS matrices="<<matrices<<" values="<<values<<" packed_bytes="<<bytes
        <<" BF16="<<bf<<" TP4_down_slices="<<down<<" vocab_slices="<<vocab<<" diff_bits="<<errors<<endl;
    return matrices==454&&bf==254&&down==228&&vocab==8&&errors==0?0:1;
}catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
