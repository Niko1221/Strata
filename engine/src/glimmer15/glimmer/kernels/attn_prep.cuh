#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace glimmer::target {
using B = __nv_bfloat16;
struct alignas(4) KV32 {
    unsigned char bits[16];
    half scale, offset;
    __device__ B get(int i) const {
        return __float2bfloat16(((int(bits[i/2]) >> (4*(i%2)) & 15)
                                + __half2float(offset)) * __half2float(scale));
    }
};
static_assert(sizeof(KV32)==20);
// Retain the preceding window while preparing up to 128 causal rows.
// Callers must size the local cache using this constant, including decode.
constexpr int ring=2048+128;
// K and V each [slots, kvheads, 128] BF16 or [slots, kvheads, 4] KV32.
// pos is the committed count. bucket is an upper bound on pos + rows.
struct Cache {
    void *k,*v;
    int *pos;
    int bucket, heads; // local Q count 32,16,8
    bool global;
    const int *error=nullptr; // poisoned graph state: suppress cache access
    __host__ __device__ int kv() const { return heads==32 ? 2 : 1; }
    __host__ __device__ int index(int t,int h) const {
        return (global?t:t%ring)*kv()+h;
    }
};
// Gate logits remain BF16 until merge. q is normalized/rotated in place.
void prepare(Cache,int rows,B *q,const B *k,const B *v,cudaStream_t);
struct Quant {
    signed char *a;
    half *scale;
    int *sum;
    float *amax;
    int phase=0; // first global column mod 256 for TP4 down
};
struct Partial { float y[128],peak,mass; };
inline int splits(Cache c,int chunk) {
    // For a known short prompt the ring never wraps. Avoid empty CTAs.
    int limit=c.global?c.bucket:ring-1+chunk-1;
    if(!c.global&&c.bucket>0&&c.bucket<=2048)limit=c.bucket;
    return (limit+chunk-1)/chunk;
}
// rows=1..128. Workspace [rows,heads,splits(c,chunk)]. Passing amax alone defers quant to quantize().
void init_attention(); // once per device before graph capture
void attention(Cache,int rows,int chunk,const B *q,const B *gate,
               B *out,Partial*,Quant,cudaStream_t);
void quantize_local(int,int,const B*,Quant,cudaStream_t);
void quantize(int rows,int width,const B*,Quant,cudaStream_t);
void swiglu(int rows,int width,const B *gate,const B *up,B *out,Quant,cudaStream_t,bool legacy=false);
// Optional branch. Null post means branch is already normalized (embedding stage).
// Raw BF16 HF weights. final=true for unshifted final RMS gain.
void norm(int rows,B *residual,const B *branch,const B *post,const B *pre,
          B *out,Quant,bool final,cudaStream_t);
}
