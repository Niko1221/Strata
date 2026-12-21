#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {
// Per-layer temporal bound. The sum of four rectified dot products changes
// by at most max_key_norm * sum_h ||query_delta_h||, plus roundoff.
struct MuseCone {
    float previous[512], tau;
    double max_norm, cutoff;
    int pages;
    unsigned skipped;
};

// Each row of partial holds the open page sum immediately after that
// row. Completed pages before the retained prefix cannot have changed.
inline cudaError_t muse_index_restore(float* keys, const float* partial, MuseCone* cone,
                                       int64_t end, size_t keep, cudaStream_t stream) {
    if (end%4) {
        const auto status = cudaMemcpyAsync(keys+(end/4)*128, partial+(keep-1)*128,
                                             128*sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (status!=cudaSuccess) return status;
    }
    // Drop any bound calculated from a rejected query. Zero live scores
    // force a full scan on the next query and a fresh maximum key norm.
    return cone ? cudaMemsetAsync(cone,0,sizeof(MuseCone),stream) : cudaSuccess;
}

static __global__ void muse_cone_prepare(MuseCone* c, const float* q, const float* keys, int pages) {
    if (threadIdx.x) return;
    for (int i=c->pages; i<pages; ++i) {
        double sq=0;
        for (int j=0;j<128;++j) {
            const double x=keys[128*i+j];
            sq += x*x;
        }
        if (!isfinite(sq)) c->max_norm = INFINITY;
        else c->max_norm = fmax(c->max_norm, sqrt(sq));
    }
    double movement=0, magnitude=0;
    for (int h=0;h<4;++h) {
        double sq=0, a=0, b=0;
        for (int d=128*h;d<128*(h+1);++d) {
            const double x=q[d], y=c->previous[d];
            sq+=(x-y)*(x-y); a+=x*x; b+=y*y;
            c->previous[d]=q[d];
        }
        movement+=sqrt(sq);
        magnitude+=sqrt(a)+sqrt(b);
    }
    // 128 FP32 products and additions per head, then four nonnegative
    // terms. Allow > 2x gamma_260 for each score and a subnormal floor.
    const double radius=c->max_norm*(movement+0.00004*magnitude)+1e-30;
    // The old winner can fall by radius and a challenger rise by radius.
    c->cutoff=isfinite(radius) && isfinite(c->tau) && magnitude*c->max_norm < 1e37
              ? double(c->tau)-2*radius : -1.;
}

// One thread per head keeps the accumulation order of MuseIndex::normalize.
// Page j doubles as the running sum until token 4j+3 closes the page.
static __global__ void muse_index_update(float* qk, float* keys, const float* norms, int pos, float eps) {
    const int h = threadIdx.x;
    float* x = h == 4 ? keys + (pos / 4) * 128 : qk + h * 128;
    if (h == 4) {
        for (int d = 0; d < 128; ++d)
            x[d] = __fadd_rn(pos % 4 ? x[d] : 0.f, __fmul_rn(qk[512 + d], .25f));
        if (pos % 4 != 3) return;
        pos -= 3;
        norms += 128;
    } else if (pos < 2051) return;
    float sq = 0;
    for (int d = 0; d < 128; ++d) sq = __fadd_rn(sq, __fmul_rn(x[d], x[d]));
    const float scale = 1.f / sqrtf(sq / 128.f + eps);
    for (int d = 0; d < 128; ++d) x[d] *= scale * (1.f + norms[d]);
    for (int d = 0; d < 32; ++d) {
        const double angle = pos * pow(1e7, -d / 32.);
        const float c = (float)cos(angle), s = (float)sin(angle);
        const float a = x[d], b = x[d+32];
        x[d] = __fsub_rn(__fmul_rn(a,c), __fmul_rn(b,s));
        x[d+32] = __fadd_rn(__fmul_rn(a,s), __fmul_rn(b,c));
    }
}

// Before the 513th complete page, attention reads every available key.
// Only the last 128 projection outputs contribute to the future index.
// Each CTA owns one page. Keep both the quarter-sum order and the serial
// FP32 square sum of muse_index_update, including across batch boundaries.
static __global__ void muse_index_append_keys(const float* projected, float* keys, const float* norms,
                                               int start, int rows, float eps, const int* cursor,
                                               float* partial = nullptr) {
    if (cursor) start = *cursor;
    const int page = start / 4 + (int) blockIdx.x;
    const int first = 4 * page, stop = min(start + rows, first + 4);
    if (first >= stop) return;
    const int d = threadIdx.x;
    float* out = keys + 128 * page;
    float v = start > first ? out[d] : 0.f;
    for (int p = max(start, first); p < stop; ++p) {
        v = __fadd_rn(v, __fmul_rn(projected[(p - start) * 128 + d], .25f));
        if (partial) partial[(p - start) * 128 + d] = v;
    }
    if (stop != first + 4) {
        out[d] = v;
        return;
    }

    __shared__ float tmp[128], scale;
    tmp[d] = __fmul_rn(v, v);
    __syncthreads();
    if (d == 0) {
        float sq = 0.f;
        for (int i = 0; i < 128; ++i) sq = __fadd_rn(sq, tmp[i]);
        scale = 1.f / sqrtf(sq / 128.f + eps);
    }
    __syncthreads();
    v *= scale * (1.f + norms[128 + d]);
    tmp[d] = v;
    __syncthreads();
    if (d < 32) {
        const double angle = first * pow(1e7, -d / 32.);
        const float c = (float)cos(angle), s = (float)sin(angle);
        out[d] = __fsub_rn(__fmul_rn(v, c), __fmul_rn(tmp[d+32], s));
        out[d+32] = __fadd_rn(__fmul_rn(v, s), __fmul_rn(tmp[d+32], c));
    } else if (d >= 64) out[d] = v;
}

static __global__ void muse_index_scores(const float* q, const float* keys, uint64_t* ranks, int pages, MuseCone* c=nullptr, float* last=nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pages) return;
    if (c && i<c->pages && last[i]>=0 && last[i]<c->cutoff) {
        last[i]=-1; // stale bounds are never reused
        ranks[i]=0;
        atomicAdd(&c->skipped,1u);
        return;
    }
    float score = 0;
    for (int h = 0; h < 4; ++h) {
        float dot = 0;
        for (int d = 0; d < 128; ++d)
            dot = __fadd_rn(dot, __fmul_rn(q[h*128+d], keys[i*128+d]));
        score += fmaxf(0.f, dot);
    }
    if (c) last[i]=score;
    // Scores are nonnegative. Prefer the earlier page on a tie.
    ranks[i] = (uint64_t(__float_as_uint(score)) << 32) | ~uint32_t(i);
}

// Find the 512th largest unique rank, four bits at a time.
static __global__ void muse_index_mask(const uint64_t* ranks, uint8_t* mask, int pages, MuseCone* c=nullptr) {
    __shared__ int bins[16], remaining;
    __shared__ uint64_t prefix;
    int t = threadIdx.x;
    if (!t) { prefix = 0; remaining = 512; mask[pages] = 1; }
    uint64_t known = 0;
    for (int bit = 60; bit >= 0; bit -= 4) {
        if (t < 16) bins[t] = 0;
        __syncthreads();
        for (int i = t; i < pages; i += blockDim.x)
            if ((ranks[i] & known) == prefix) atomicAdd(&bins[(ranks[i] >> bit) & 15], 1);
        __syncthreads();
        if (!t) {
            int digit = 15;
            while (remaining > bins[digit]) remaining -= bins[digit--];
            prefix |= uint64_t(digit) << bit;
        }
        known |= uint64_t(15) << bit;
        __syncthreads();
    }
    if (!t && c) { c->pages=pages; c->tau=__uint_as_float(unsigned(prefix>>32)); }
    for (int i = t; i < pages; i += blockDim.x) mask[i] = ranks[i] >= prefix;
}
}
