// Included in attention.cu's anonymous namespace. Masked phases preserve the
// original token/rank output layout and the exact per-expert reduction kernels.
__global__ void window_publish_k(WindowMailbox* m,const int32_t* ids,int n) {
    const int i=threadIdx.x;if(i<n)m->ids[i]=ids[i];
    if(i==0){m->stall[0]=0;m->stall[1]=0;}
    __syncthreads();__threadfence_system();__syncthreads();
    if(i==0){const uint32_t e=m->request+1;if(!e)m->error=1;else m->request=e;}
}
/// Rewrite #4 (`device_hits_plan`) + C10 Zero-Doorbell Partial-Hit Tier-0 Dispatch (`OverlappedMoeV2`):
/// Checks Region 0 (`[0, permanent_slots)`) resident slots directly on GPU:
///   - When ALL `n` routed experts hit: populates `dev_index[0..batches]` and publishes `m->fast_epoch = e`
///     (ZERO host stall for all phases!).
///   - When SOME experts hit and SOME miss (partial hit, `enable_tier0_zd != 0`): STILL populates
///     `dev_index[0..n-1]` with every Region-0 hit (and `-1` for misses) and publishes `m->tier0_dev_epoch = e`
///     so GPU immediately launches `ph=0` Tier-0 VRAM experts with ZERO host-plan doorbell wait while the host
///     concurrently plans misses, launches CPU workers, and streams H2D DMA for `ph >= 1`!
__global__ void window_publish_fast_k(WindowMailbox* m, const int32_t* ids, int32_t* dev_index,
                                      const int32_t* device_slot_of, int n_expert, int permanent_slots,
                                      int n, int batches, unsigned long long* fast_counter,
                                      unsigned long long* tier0_counter, int enable_tier0_zd) {
    __shared__ int s_all_hit;
    __shared__ int s_any_hit;
    const int i = threadIdx.x;
    if (i == 0) { s_all_hit = 1; s_any_hit = 0; m->stall[0] = 0; m->stall[1] = 0; }
    __syncthreads();
    int32_t s = -1;
    if (i < n) {
        const int32_t e = ids[i];
        m->ids[i] = e;
        if (e >= 0 && e < n_expert) s = device_slot_of[e];
        if (s < 0 || s >= permanent_slots) {
            s = -1;
            atomicExch(&s_all_hit, 0);
        } else {
            atomicExch(&s_any_hit, 1);
        }
    }
    __syncthreads();
    const bool all_hit = (s_all_hit != 0);
    const bool partial_tier0 = (!all_hit && enable_tier0_zd != 0 && s_any_hit != 0);
    if (all_hit) {
        if (i < n) dev_index[i] = s;
        else if (i < kWindowEntries) dev_index[i] = -1;
        for (int ph = 1; ph <= batches; ++ph) {
            if (i < kWindowEntries) dev_index[ph * kWindowEntries + i] = -1;
        }
        if (i < kWindowTokens) m->cpu_mask[i] = 0;
    } else if (partial_tier0) {
        // C10: Populate Phase-0 Tier-0 resident hits directly on GPU so GPU starts ph=0 with 0 host doorbell!
        if (i < n) dev_index[i] = s;
        else if (i < kWindowEntries) dev_index[i] = -1;
    }
    __syncthreads();
    __threadfence_system();
    __syncthreads();
    if (i == 0) {
        const uint32_t e = m->request + 1;
        if (!e) m->error = 1;
        else {
            if (all_hit) {
                m->fast_epoch = e;
                m->tier0_dev_epoch = e;
                __threadfence_system();
                if (fast_counter != nullptr) atomicAdd(fast_counter, 1ULL);
            } else if (partial_tier0) {
                m->tier0_dev_epoch = e;
                __threadfence_system();
                if (tier0_counter != nullptr) atomicAdd(tier0_counter, 1ULL);
            }
            m->request = e;
        }
    }
}
__device__ __forceinline__ uint32_t ld_sys_u32_acq(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
#else
    return *p;
#endif
}
template <typename V> __device__ __forceinline__ V ld_cv_vec(const void* p) {
#if defined(__CUDA_ARCH__)
    return __ldcv(static_cast<const V*>(p));
#else
    return *static_cast<const volatile V*>(p);
#endif
}
__device__ __forceinline__ void sys_fence_legacy() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    __threadfence_system();
#endif
}
__global__ void window_plan_ph0_k(WindowMailbox* m, int32_t* indices, int n) {
    static_assert(kWindowEntries % 4 == 0 && kWindowTopK % 4 == 0 && offsetof(WindowMailbox, index) % 16 == 0, "align");
    int skip = 0, err = 0;
    if (threadIdx.x == 0) {
        const uint32_t req = m->request; err = (m->error != 0u);
        if (!err && (m->fast_epoch == req || m->tier0_dev_epoch == req)) skip = 1;
        else if (!err) {
            while (ld_sys_u32_acq(&m->plan_ready) < req && !ld_sys_u32_acq(&m->error)) STRATA_HY4_NAP(128);
            err = (ld_sys_u32_acq(&m->error) != 0u);
        }
    }
    if (__shfl_sync(0xffffffffu, skip, 0)) return;
    err = __shfl_sync(0xffffffffu, err, 0);
    sys_fence_legacy();
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    for (int i = threadIdx.x; i < (n >> 2); i += blockDim.x)
        reinterpret_cast<int4*>(indices)[i] = err ? neg1 : ld_cv_vec<int4>(&m->index[0][i << 2]);
}
__global__ void window_plan_misses_k(WindowMailbox* m, int32_t* indices, int n, int batches) {
    static_assert(kWindowEntries % 4 == 0 && offsetof(WindowMailbox, index) % 16 == 0, "align");
    __shared__ int s_skip, s_err;
    if (threadIdx.x == 0) {
        const uint32_t req = m->request; int err = (m->error != 0u);
        s_skip = (!err && m->fast_epoch == req);
        if (!s_skip && !err) {
            while (ld_sys_u32_acq(&m->plan_ready) < req && !ld_sys_u32_acq(&m->error)) STRATA_HY4_NAP(128);
            err = (ld_sys_u32_acq(&m->error) != 0u);
        }
        s_err = err;
    }
    __syncthreads();
    if (s_skip) return;
    sys_fence_legacy();
    const int n4 = n >> 2, total_v4 = batches * n4, err = s_err;
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    for (int v = threadIdx.x; v < total_v4; v += blockDim.x) {
        const int ph = 1 + v / n4, off4 = v % n4;
        reinterpret_cast<int4*>(indices + ph * kWindowEntries + (off4 << 2))[0] =
            err ? neg1 : ld_cv_vec<int4>(&m->index[ph][off4 << 2]);
    }
}
__global__ void window_wait_k(WindowMailbox* m,int ph) {
    if(threadIdx.x==0) {
        const uint32_t req=m->request;
        if(m->fast_epoch==req&&!m->error)return;
        const long long t0=clock64();
        while(ld_sys_u32_acq(&m->ready[ph])<req&&!ld_sys_u32_acq(&m->error))STRATA_HY4_NAP(128);
        m->stall[0]=m->stall[0]+(unsigned long long)(clock64()-t0);
    }
    sys_fence_legacy();
}
__global__ void window_consumed_k(WindowMailbox* m,int ph) {
    if(m->fast_epoch==m->request&&!m->error)return;
    __threadfence_system();if(threadIdx.x==0)m->consumed[ph]=m->request;
}
__global__ void window_done_k(WindowMailbox* m) {
    __threadfence_system();if(threadIdx.x==0)m->done=m->request;
}
__global__ void window_cpu_input_k(WindowMailbox* m,const float* input,float* host,int size) {
    if((size&3)==0) {
        const auto* s4=reinterpret_cast<const float4*>(input);
        auto* d4=reinterpret_cast<float4*>(host);
        for(int i=threadIdx.x;i<(size>>2);i+=blockDim.x)d4[i]=s4[i];
    } else for(int i=threadIdx.x;i<size;i+=blockDim.x)host[i]=input[i];
    __threadfence_system();__syncthreads();
    if(threadIdx.x==0)m->cpu_input_ready=m->request;
}
__global__ void window_cpu_parts_k(WindowMailbox* m,const float* host,float* parts,int dim) {
    const int entry=blockIdx.x;
    __shared__ int s_mine,s_any,s_err;
    if(threadIdx.x==0) {
        const bool mine=(m->cpu_mask[entry/kWindowTopK] & (1u<<(entry%kWindowTopK)))!=0;
        bool any=mine;
        if(!entry)for(int t=0,nt=gridDim.x/kWindowTopK;t<nt;++t)any|=m->cpu_mask[t]!=0;
        s_mine=mine;s_any=any;s_err=0;
        if(any) {
            const uint32_t req=m->request;
            const long long t0=clock64();
            while(ld_sys_u32_acq(&m->cpu_ready)<req&&!ld_sys_u32_acq(&m->error))STRATA_HY4_NAP(128);
            if(!entry)m->stall[1]=m->stall[1]+(unsigned long long)(clock64()-t0);
            s_err=(ld_sys_u32_acq(&m->error)!=0u);
        }
    }
    __syncthreads();
    if(!s_any||s_err||!s_mine)return;
    sys_fence_legacy();
    if((dim&3)==0) {
        const float* src=host+(std::size_t)entry*dim;
        auto* dst=reinterpret_cast<float4*>(parts+(std::size_t)entry*dim);
        for(int i=threadIdx.x;i<(dim>>2);i+=blockDim.x)dst[i]=ld_cv_vec<float4>(src+(i<<2));
    } else for(int i=threadIdx.x;i<dim;i+=blockDim.x)parts[entry*dim+i]=host[entry*dim+i];
}
__global__ void window_repeat_k(const float* x,float* y,int dim,int n) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n*dim;i+=gridDim.x*blockDim.x)
        y[i]=x[(i/dim/kWindowTopK)*dim+i%dim];
}
// The draft block's whole top-k goes to the CPU: publish the routed ids and the latent input, then
// spin for the answer. One block each - the payloads are 16 ids, 1536 floats in and 16x1536 out.
__global__ void draft_cpu_publish_k(DraftMailbox* m,const int32_t* ids,const float* input,
                                    float* host,int dim,int k) {
    for(int i=threadIdx.x;i<k;i+=blockDim.x)m->ids[i]=ids[i];
    for(int i=threadIdx.x;i<dim;i+=blockDim.x)host[i]=input[i];
    __syncthreads();__threadfence_system();__syncthreads();
    if(!threadIdx.x){const uint32_t e=m->request+1;if(!e)m->error=1;else m->request=e;}
}
__global__ void draft_cpu_parts_k(DraftMailbox* m,const float* host,float* parts,int n) {
    if(!threadIdx.x)while(m->done<m->request&&!m->error)STRATA_HY4_NAP(128);
    __syncthreads();__threadfence_system();
    if(m->error)return;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)parts[i]=host[i];
}
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(STRATA_USE_HIP)
__global__ void window_condition_k(const int* index,int n,cudaGraphConditionalHandle handle) {
    int any=0;for(int i=threadIdx.x;i<n;i+=blockDim.x)any|=index[i]>=0;
    any=__any_sync(0xffffffffu,any);if(!threadIdx.x)cudaGraphSetConditional(handle,any);
}
struct WindowConditional {
    cudaStream_t main=nullptr,body=nullptr;cudaGraphNode_t node=nullptr;
    cudaStream_t begin(cudaStream_t stream,const int* index,int n,bool has_cycle1_empty_exit=false) {
        static const int env_mode=[] {
            const char* l=std::getenv("STRATA_HY4_FLASH_DEVICE_LOOP");
            if(l&&std::atoi(l)!=0)return 0;
            const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_SKIP_EMPTY");
            if(e&&e[0]!='\0')return std::atoi(e)!=0?1:0;
            return -1;
        }();
        bool on=false;
        if(env_mode>=0) on=(env_mode!=0);
        else if(!has_cycle1_empty_exit) {
            int major=0;
            const int dev=strata::hy4_flash::own::engine_device();
            on=cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)==cudaSuccess&&major>=12;
        }
        if(!on)return stream;
        auto checked=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("window conditional: ")+cudaGetErrorString(e));};
        // Create the side stream during eager warmup, never lazily inside capture.
        // One side stream per device (strata::hy4_flash::own::device_side_stream: created while that device is current).
        cudaStream_t side=strata::hy4_flash::own::device_side_stream();
        if(!side)throw std::runtime_error("window conditional: the side stream could not be created");
        cudaStreamCaptureStatus status;cudaGraph_t graph=nullptr;
        checked(cudaStreamGetCaptureInfo(stream,&status,nullptr,&graph));
        if(status!=cudaStreamCaptureStatusActive)return stream;
        cudaGraphConditionalHandle handle;
        checked(cudaGraphConditionalHandleCreate(&handle,graph,0,0));
        window_condition_k<<<1,32,0,stream>>>(index,n,handle);
        const cudaGraphNode_t* deps=nullptr;const cudaGraphEdgeData* edges=nullptr;size_t count=0;
        checked(cudaStreamGetCaptureInfo(stream,&status,nullptr,&graph,&deps,&edges,&count));
        cudaGraphNodeParams params{};params.type=cudaGraphNodeTypeConditional;
        params.conditional.handle=handle;params.conditional.type=cudaGraphCondTypeIf;params.conditional.size=1;
        checked(cudaGraphAddNode(&node,graph,deps,edges,count,&params));
        strata::hy4_flash::dfly_cond::record_cuda13_if_capture(1);
        checked(cudaStreamUpdateCaptureDependencies(stream,&node,nullptr,1,cudaStreamSetCaptureDependencies));
        checked(cudaStreamBeginCaptureToGraph(side,params.conditional.phGraph_out[0],nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal));
        main=stream;body=side;return body;
    }
    void finish() {
        if(!body)return;
        cudaGraph_t graph=nullptr;const auto e=cudaStreamEndCapture(body,&graph);body=nullptr;
        if(e!=cudaSuccess)throw std::runtime_error("window conditional body capture failed");
    }
    ~WindowConditional(){if(body){cudaGraph_t g=nullptr;cudaStreamEndCapture(body,&g);}}
};
#else
struct WindowConditional {cudaStream_t begin(cudaStream_t s,const int*,int,bool=false){return s;}void finish(){}};
#endif
namespace window_t4_fallback {
template <typename... Args> inline bool fused_gu_swiglu_enabled(Args...) noexcept { return false; }
inline bool mmvq_window_pair_swiglu_quant(...) { return false; }
inline bool mmvq_grouped_pair_swiglu_quant(...) { return false; }
} // namespace window_t4_fallback
namespace window_t4_call {
using namespace window_t4_fallback;
using namespace strata::hy4_flash::own;
inline bool try_window_pair_swiglu_quant(int type, const void* w_gate, std::size_t gs,
                                         const void* w_up, std::size_t us, const void* x, std::size_t xs,
                                         void* y_q8, int n_in, int n_out, int entries, float clamp,
                                         const int32_t* indices, int tokens, void* stream) {
    return fused_gu_swiglu_enabled() &&
           mmvq_window_pair_swiglu_quant(type, w_gate, gs, w_up, us, x, xs, y_q8,
                                         n_in, n_out, entries, clamp, indices, tokens, stream);
}
inline bool try_grouped_pair_swiglu_quant(int type, const void* w_gate, std::size_t gs,
                                          const void* w_up, std::size_t us, const void* x, std::size_t xs,
                                          void* y_q8, int n_in, int n_out, int n_group, float clamp,
                                          const int32_t* w_index, void* stream) {
    return fused_gu_swiglu_enabled() &&
           mmvq_grouped_pair_swiglu_quant(type, w_gate, gs, w_up, us, x, xs, y_q8,
                                          n_in, n_out, n_group, clamp, w_index, stream);
}
} // namespace window_t4_call

// Plan 3 T3: split issue (host CPU input publication) and collect (GPU hits + staged misses + CPU parts)
// so dual-group staggered verify can overlap Group B's RAM/CPU work with Group A's GPU execution.
static void window_experts_collect_group(WindowMailbox* mailbox, int32_t* dev_index,
                                         const float* cpu_parts, float* parts_out,
                                         const WindowExperts& d, const LatentMoeWeights& w,
                                         void* xq, float* gate, float* up, void* hq,
                                         int dim, int ff, int nt_grp, int stage_width,
                                         float clamp, void* stream,
                                         const own::VerifyDedupPlan* dedup_plan = nullptr) {
    const int n = nt_grp * kWindowTopK;
    const int batches = (n + stage_width - 1) / stage_width;
    auto s = static_cast<cudaStream_t>(stream);
    const auto xb = own::act_size(dim, 1), hb = own::act_size(ff, 1);
    window_plan_ph0_k<<<1, 32, 0, s>>>(mailbox, dev_index, n);
    static const bool pair = [] { const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_PAIR"); return !e || std::atoi(e) != 0; }();
    static const bool grouped = [] { const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_GROUPED"); return e && std::atoi(e) != 0; }();
    static const bool compact = [] { const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_COMPACT"); return e && std::atoi(e) != 0; }();
    static const bool compact_rows = [] { const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_COMPACT_ROWS"); return e && std::atoi(e) != 0; }();
    static const int stripes = [] { const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_STRIPES"); return e ? std::max(0, std::min(32, std::atoi(e))) : 0; }();
    static const bool skip_idle_miss = [] { const char* e = std::getenv("STRATA_HY4_FLASH_SKIP_IDLE_MISS"); return !e || std::atoi(e) != 0; }();
    const int n4_per_ph = n >> 2;
    const int miss_thr = (batches * n4_per_ph <= 32) ? 32 : 128;
    for (int ph = 0; ph <= batches; ++ph) {
        if (ph == 1) window_plan_misses_k<<<1, miss_thr, 0, s>>>(mailbox, dev_index, n, batches);
        const int32_t* index = dev_index + ph * kWindowEntries;
        WindowConditional conditional;
        const auto main = s;
        if (ph && !skip_idle_miss) window_wait_k<<<1, 32, 0, s>>>(mailbox, ph - 1);
        if (ph) { s = conditional.begin(s, index, n, dedup_plan != nullptr); stream = s; }
        if (ph && skip_idle_miss) window_wait_k<<<1, 32, 0, s>>>(mailbox, ph - 1);
        if (dedup_plan != nullptr) {
            // Stage W2 verify_dedup_v2: single weight read across colliding verify tokens, ZERO window_repeat_k,
            // skips negative slots and exits cycle-1 on empty phases across ALL SM arches (sm_61..sm_121)!
            own::verify_dedup_moe_run(
                w.gate_exps_type, w.up_exps_type, w.down_exps_type,
                d.gate, d.gate_stride, d.up, d.up_stride, d.down, d.down_stride,
                xq, index, nt_grp, kWindowTopK, dim, ff, clamp, hq, parts_out, *dedup_plan, stream);
            conditional.finish(); s = main; stream = main;
            if (ph) window_consumed_k<<<1, 32, 0, s>>>(mailbox, ph - 1);
            continue;
        }
        if (compact_rows && ph) {
            for (int t = 0; t < nt_grp; ++t) {
                const int off = t * kWindowTopK;
                const auto* qi = (char*) xq + off * xb;
                auto* gh = gate + off * ff;
                auto* uh = up + off * ff;
                void* h = (char*) hq + off * hb;
                const bool fused = pair && w.gate_exps_type == w.up_exps_type &&
                    own::mmvq_grouped_compact_pair(w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                        qi, xb, gh, uh, dim, ff, kWindowTopK, stream, index + off, 1);
                if (!fused) {
                    own::mmvq_grouped_compact_miss(w.gate_exps_type, d.gate, d.gate_stride, qi, xb, gh, dim, ff, kWindowTopK, stream, index + off, 1);
                    own::mmvq_grouped_compact_miss(w.up_exps_type, d.up, d.up_stride, qi, xb, uh, dim, ff, kWindowTopK, stream, index + off, 1);
                }
                own::swiglu_clamp_quantize_act_masked(gh, uh, h, ff, kWindowTopK, clamp, index + off, stream);
                own::mmvq_grouped_compact_miss(w.down_exps_type, d.down, d.down_stride, h, hb, parts_out + off * dim, ff, dim, kWindowTopK, stream, index + off, 1);
            }
            conditional.finish(); s = main; stream = main;
            window_consumed_k<<<1, 32, 0, s>>>(mailbox, ph - 1);
            continue;
        }
        bool swiglu_done = false;
        if (w.gate_exps_type == w.up_exps_type && !(stripes && !ph)) {
            swiglu_done = (grouped && window_t4_call::try_window_pair_swiglu_quant(
                             w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                             xq, xb, hq, dim, ff, n, clamp, index, nt_grp, stream)) ||
                        (pair && window_t4_call::try_grouped_pair_swiglu_quant(
                             w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                             xq, xb, hq, dim, ff, n, clamp, index, stream));
        }
        if (!swiglu_done) {
            const bool striped = stripes && !ph && w.gate_exps_type == w.up_exps_type &&
                own::mmvq_window_striped_pair(w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                    xq, xb, gate, up, dim, ff, n, stream, index, stripes);
            const bool fused = striped || (grouped && w.gate_exps_type == w.up_exps_type &&
                own::mmvq_window_pair(w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                    xq, xb, gate, up, dim, ff, n, index, nt_grp, stream));
            const bool paired = fused || (pair && w.gate_exps_type == w.up_exps_type &&
                own::mmvq_grouped_pair(w.gate_exps_type, d.gate, d.gate_stride, d.up, d.up_stride,
                    xq, xb, gate, up, dim, ff, n, stream, index, 1));
            if (!paired) {
                own::mmvq_grouped_context(w.gate_exps_type, d.gate, d.gate_stride, xq, xb, gate, dim, ff, n, stream, index, 1);
                own::mmvq_grouped_context(w.up_exps_type, d.up, d.up_stride, xq, xb, up, dim, ff, n, stream, index, 1);
            }
            own::swiglu_clamp_quantize_act_masked(gate, up, hq, ff, n, clamp, index, stream);
        }
        const bool striped_down = stripes && !ph && own::mmvq_window_striped(
            w.down_exps_type, d.down, d.down_stride, hq, hb, parts_out, ff, dim, n, stream, index, stripes);
        if (!striped_down) (compact && ph ? own::mmvq_grouped_compact_miss : own::mmvq_grouped_context)(
            w.down_exps_type, d.down, d.down_stride, hq, hb, parts_out, ff, dim, n, stream, index, 1);
        conditional.finish(); s = main; stream = main;
        if (ph) window_consumed_k<<<1, 32, 0, s>>>(mailbox, ph - 1);
    }
    if (cpu_parts) window_cpu_parts_k<<<n, 128, 0, s>>>(mailbox, cpu_parts, parts_out, dim);
}

void window_experts(const float* input, float* parts, const LatentMoeWeights& w,
                    int dim, int ff, int nt, float clamp, void* stream) {
    auto& d = *w.window;
    const int n = nt * kWindowTopK;
    auto s = static_cast<cudaStream_t>(stream);
    char* p = static_cast<char*>(d.scratch);
    auto take = [&](std::size_t b) { void* q = p; p += (b + 15) & ~std::size_t(15); return q; };
    float* x = (float*) take((std::size_t) n * dim * 4);
    float* gate = (float*) take((std::size_t) n * ff * 4);
    float* up = (float*) take((std::size_t) n * ff * 4);
    const auto xb = own::act_size(dim, 1), hb = own::act_size(ff, 1);
    void* xq = take(n * xb);
    void* hq = take(n * hb);

    static const bool vdedup_on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_VERIFY_DEDUP_V2");
        return !e || std::atoi(e) != 0;
    }();
    static const bool compact_rows_env = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_COMPACT_ROWS");
        return e && std::atoi(e) != 0;
    }();
    const bool use_vdedup = vdedup_on && !compact_rows_env && nt >= 2 && nt <= 8 &&
                            n <= own::kVerifyDedupMaxEntries && (ff % 32) == 0 &&
                            w.gate_exps_type == w.up_exps_type &&
                            own::verify_dedup_supported(w.gate_exps_type) &&
                            own::verify_dedup_supported(w.down_exps_type);

    const int mid = d.stagger_mid;
    if (mid > 0 && mid < nt && d.mailbox_b != nullptr && d.index_b != nullptr) {
        // Issue BOTH groups' CPU inputs immediately so the 2-deep host CPU/DMA queue overlaps
        // Group B's misses while the GPU computes Group A.
        if (d.cpu_input) window_cpu_input_k<<<1, 256, 0, s>>>(d.mailbox, input, d.cpu_input, mid * dim);
        if (d.cpu_input_b) window_cpu_input_k<<<1, 256, 0, s>>>(d.mailbox_b, input + (std::size_t) mid * dim, d.cpu_input_b, (nt - mid) * dim);
        const int n_a = mid * kWindowTopK;
        if (use_vdedup) {
            own::quantize_act(input, xq, dim, nt, stream);
            const std::size_t pbytes_a = own::verify_dedup_plan_bytes(n_a);
            const auto plan_a = own::make_verify_dedup_plan(x, n_a);
            const auto plan_b = own::make_verify_dedup_plan(reinterpret_cast<char*>(x) + pbytes_a, n - n_a);
            window_experts_collect_group(d.mailbox, d.index, d.cpu_parts, parts, d, w,
                                         xq, gate, up, hq, dim, ff, mid, kWindowStage / 2, clamp, stream, &plan_a);
            window_experts_collect_group(d.mailbox_b, d.index_b, d.cpu_parts_b, parts + (std::size_t) n_a * dim, d, w,
                                         (char*) xq + (std::size_t) mid * xb,
                                         gate + (std::size_t) n_a * ff,
                                         up + (std::size_t) n_a * ff,
                                         (char*) hq + (std::size_t) n_a * hb,
                                         dim, ff, nt - mid, kWindowStage / 2, clamp, stream, &plan_b);
            return;
        }
        window_repeat_k<<<grid_for((long long) n * dim), kBlock, 0, s>>>(input, x, dim, n);
        own::quantize_act(x, xq, dim, n, stream);
        window_experts_collect_group(d.mailbox, d.index, d.cpu_parts, parts, d, w,
                                     xq, gate, up, hq, dim, ff, mid, kWindowStage / 2, clamp, stream);
        window_experts_collect_group(d.mailbox_b, d.index_b, d.cpu_parts_b, parts + (std::size_t) n_a * dim, d, w,
                                     (char*) xq + (std::size_t) n_a * xb,
                                     gate + (std::size_t) n_a * ff,
                                     up + (std::size_t) n_a * ff,
                                     (char*) hq + (std::size_t) n_a * hb,
                                     dim, ff, nt - mid, kWindowStage / 2, clamp, stream);
        return;
    }

    if (d.cpu_input) window_cpu_input_k<<<1, 256, 0, s>>>(d.mailbox, input, d.cpu_input, nt * dim);
    if (use_vdedup) {
        own::quantize_act(input, xq, dim, nt, stream);
        const auto plan = own::make_verify_dedup_plan(x, n);
        window_experts_collect_group(d.mailbox, d.index, d.cpu_parts, parts, d, w,
                                     xq, gate, up, hq, dim, ff, nt, kWindowStage, clamp, stream, &plan);
        return;
    }
    window_repeat_k<<<grid_for((long long) n * dim), kBlock, 0, s>>>(input, x, dim, n);
    own::quantize_act(x, xq, dim, n, stream);
    window_experts_collect_group(d.mailbox, d.index, d.cpu_parts, parts, d, w,
                                 xq, gate, up, hq, dim, ff, nt, kWindowStage, clamp, stream);
}
