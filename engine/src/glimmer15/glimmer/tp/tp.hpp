#pragma once
#include "glimmer/draft/dflash_engine.hpp"
#include <vector>
namespace glimmer::comm {
using draft::Candidate;
enum class Wire {FP32,BF16,FP16,INT8};
struct Bells;
struct Counters;
struct Rank {
    int id,size;
    Bells* bell[4];
    uint4* data[4];
    Counters* counter;
};
// Construct one Group per topology. Local ids are indices into devices.
// Use one stream per rank, same call order on all devices. Change SUM CTA
// count only at a quiescent boundary. A fault invalidates the whole group.
class Group {
    Rank ranks[4]{};
    int dev[4]{},count=0;
    bool peer=false;
public:
    Group()=default;
    Group(const Group&)=delete;
    Group& operator=(const Group&)=delete;
    ~Group();
    bool init(const std::vector<int>& devices,bool probe_ok);
    Rank operator[](int i)const{return ranks[i];}
    bool direct()const{return peer;}
    bool healthy()const; // after synchronizing all streams
};
bool probe(const std::vector<int>& devices,int timeout_ms=20000);
cudaError_t sum(Rank,const float*,float*,int n,Wire,bool rsag,int blocks,int threads,cudaStream_t);
// Pair exchange of contiguous column shards into a [rows,2*width] tensor.
cudaError_t gather_pair(Rank,const __nv_bfloat16*,__nv_bfloat16*,int rows,int width,cudaStream_t);
enum class Algorithm {Butterfly,Direct,Scatter};
cudaError_t sum16(Rank,const float*,float*,int n,Algorithm,int blocks,int threads,cudaStream_t);
void amax(Rank,const float*,float*,cudaStream_t,int rows=16);
// Inputs are sorted by descending score then ascending global ID.
void merge(Rank,const Candidate*,Candidate*,bool draft,cudaStream_t);
}
