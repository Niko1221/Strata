#include "fn_qsa_stream.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <dpct/dpct.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

// Compare both the kernel output and the order of equal scores. The stride
// corresponds to a 131584-token session even for short test inputs.
int main() {
    auto& q = dpct::get_in_order_queue();
    namespace k = strata::kernels;
    if (!k::fn_qsa::supported(q)) return 77;
    const auto s = k::qsa_real_shapes();
    constexpr int rows=8, stride=131584/4+2, cap=2051;
    std::vector<float> scores(rows * stride);
    std::vector<int> steps(rows*k::kStepCount), ref(rows * cap), got(rows * cap);
    auto* a=sycl::malloc_device<float>(scores.size(), q);
    auto* b=sycl::malloc_device<int>(steps.size(), q);
    auto* x=sycl::malloc_device<int>(ref.size(), q);
    auto* y=sycl::malloc_device<int>(ref.size(), q);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f,1.f);
    auto sample = [&](size_t size) {
        std::vector<float> data(size);
        for (auto& v : data) v = nd(rng);
        auto *ptr = sycl::malloc_device<float>(size, q);
        q.memcpy(ptr,data.data(),size*sizeof(float)).wait_and_throw();
        return ptr;
    };
    auto* pooled = sample(stride*128);
    auto* dead = sample(128);
    auto* query = sample(rows*512);
    auto* score16 = sycl::malloc_device<float>(scores.size(),q);
    std::vector<float> expected(scores.size());
    for (int n : {2059, 4096, 4352, 5119, 5120, 6143, 6144, 6145, 6152, 8193, 16383, 16384, 16385, 32768, 33024,
                  65536, 131072, 131073, 131583, k::fn_qsa::max_cells}) {
        for (int pattern=0; pattern<4; ++pattern) {
            for (int i = 0; i < rows; ++i) {
                int cells = n-i;
                int* t=steps.data()+i*k::kStepCount;
                t[k::kStepPos]=cells-1; t[k::kStepNKv]=cells;
                t[k::kStepNBid]=cells / 4; t[k::kStepWidth]=cap;
                for (int j = 0; j < stride; ++j) {
                    float v = (int(rng()%16001)-8000)*0.001f;
                    if (pattern==1) v=float(int(rng()%17)-8);
                    if (pattern==2) v=(j&1) ? -0.f : 0.f;
                    if (pattern==3) v=j%3 ? -1.f : std::numeric_limits<float>::quiet_NaN();
                    scores[i*stride+j]=v;
                }
            }
            q.memcpy(a,scores.data(),scores.size()*sizeof(float));
            q.memcpy(b,steps.data(),steps.size()*sizeof(int));
            q.fill(x,-1,ref.size());q.fill(y,-2,ref.size());
            k::qsa_block_topk_ref(a,b,rows,stride,cap,s,x,&q);
            k::fn_qsa::select512(q,a,b,rows,stride,cap,y);
            q.memcpy(ref.data(),x,ref.size()*sizeof(int));
            q.memcpy(got.data(),y,ref.size()*sizeof(int)).wait_and_throw();
            if (ref!=got) {
                const auto i=std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin();
                std::fprintf(stderr,"cells %d pattern %d at %zu: %d vs %d\n",n,pattern,size_t(i),ref[i],got[i]);
                return 1;
            }
            if (n <= 16384) {
                q.fill(y,-2,ref.size());
                k::fn_qsa::select256(q,a,b,rows,stride,cap,y);
                q.memcpy(got.data(),y,ref.size()*sizeof(int)).wait_and_throw();
                if (ref!=got) {
                    std::fprintf(stderr,"short selector differs at cells=%d pattern=%d\n",n,pattern);
                    return 1;
                }
            }
        }
        for (int nq : {1,2,3,4,6,8}) {
            k::qsa_block_scores(pooled,dead,query,b,nq,stride,s,a,&q);
            k::fn_qsa::scores(q,pooled,dead,query,b,nq,stride,score16);
            q.memcpy(expected.data(),a,nq*stride*sizeof(float));
            q.memcpy(scores.data(),score16,nq*stride*sizeof(float)).wait_and_throw();
            for (int r=0;r<nq;++r) {
                int len = steps[r*k::kStepCount+k::kStepNBid]+1;
                if (std::memcmp(expected.data()+r*stride,scores.data()+r*stride,len*sizeof(float))) {
                    std::fprintf(stderr, "score mismatch at cells=%d nq=%d row=%d\n",n,nq,r);
                    return 1;
                }
            }
        }
        std::printf("max cells %d: matched %d ids including ties and partial blocks\n",n,4*rows*cap);
    }
    sycl::free(score16,q);
    sycl::free(query,q);
    sycl::free(dead,q);
    sycl::free(pooled,q);
    sycl::free(y,q);sycl::free(x,q);sycl::free(b,q);sycl::free(a,q);
    return 0;
}
