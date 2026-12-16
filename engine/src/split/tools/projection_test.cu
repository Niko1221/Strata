#include "../src/projection.cuh"
#include <cassert>
#include <cstdio>
namespace fnx {
// Synthetic pending FFN, zero injection logits (unit gain).
static __global__ void fold(float* r, const float* bo) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) r[blockIdx.x*D+i] += bo[blockIdx.x*N+i%N];
}
void hc_write(float* r, const float* bo, const float*, int t, void* s) {
    fold<<<t,256,0,(cudaStream_t)s>>>(r,bo);
}
}
using namespace fnx;
void check(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void run(int t, int layer, float scale) {
    auto& p = projection(); p.scale = scale; p.first = 2; p.last = NL;
    p.rows.resize(NL*N);
    std::vector<float> v(N); v[0]=3; v[1]=4;
    Tensor a; a.ne[0]=N; a.n_dims=1; a.nbytes=N*4; a.data=(const uint8_t*)v.data();
    p.put(2,a); p.put(NL,a);
    float *mem, *table;
    const int total = t*(D+N)+64;
    check(cudaMalloc(&mem,total*4)); check(cudaMalloc(&table,NL*N*4));
    check(cudaMemcpy(table,p.rows.data(),NL*N*4,cudaMemcpyHostToDevice));
    std::vector<float> x(total,1); // trailing KV guard
    check(cudaMemcpy(mem,x.data(),total*4,cudaMemcpyHostToDevice));
    project_ffn(layer,t,mem,mem+t*D,nullptr,table,nullptr);
    check(cudaMemcpy(x.data(),mem,total*4,cudaMemcpyDeviceToHost));
    const bool active = layer >= 1 && scale != 0;
    for(int i=0;i<t*D;i++) assert(std::abs(x[i]-(active ? 2-scale*2.8f*v[i%N]/5 : 1)) < 1e-5f);
    for(int i=t*D;i<total;i++) assert(x[i]==((active && i<total-64)?0:1));
    check(cudaFree(mem)); check(cudaFree(table));
}
int main() {
    for(int t : {1,7}) {run(t,0,1); run(t,1,1); run(t,NL-1,.5f); run(t,1,0);}
    puts("PASS global 1/2/NL, single fold, 1/7 rows, KV guard, zero scale");
}
