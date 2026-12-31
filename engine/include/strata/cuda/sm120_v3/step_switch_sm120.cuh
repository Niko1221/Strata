#pragma once
// step_switch_sm120.cuh — one CUDA graph for a decode step whose number of rows is chosen on the GPU, from the probability of the first draft. Needs CUDA 12.8 or later (switch nodes).
//
// Why: for an engine that queues several steps ahead and never waits for the GPU. It is not faster than a host that reads the probability and launches the next graph: in the loop with
// the real model the two differed by 0.3% at most, in both directions.
//
//   cudaGraph_t graph;  cudaGraphCreate(&graph, 0);
//   capture_switch(graph, stream, inner,                            // inner: a second stream that is only used for capturing
//                  report, rows, device_rule,                       // Report of the first draft and Rule::rows in device memory (int [10])
//                  [&](int rows, cudaStream_t s) { return ...; },   // the launches for 1, 2 and 3 rows; the first one must not be linked to anything in front (pdl = false)
//                  [&](cudaStream_t s) { return ...; });            // what follows in every case, for example the next first draft; its first launch must not be linked either
//   cudaGraphInstantiate(&exec, graph, 0);
// The rule and the report are read when the graph runs, so both may change between launches. Without a draft (token = -1) the step has 1 row.
#include "nemo_draft_sm120.cuh"

namespace strata::cuda::sm120_v3::nemo_draft {
namespace detail {
template <int = 0>
__global__ void decide_kernel(const Report* report, const int* rows, cudaGraphConditionalHandle handle) {
    pdl_wait_fence_trigger();
    const Report r = *report;
    int tenth = 0;
#pragma unroll
    for (int i = 1; i < 10; ++i) tenth += r.p >= 0.1f * static_cast<float>(i);
    const int m = r.token >= 0 ? rows[tenth] : 1;
    cudaGraphSetConditional(handle, m <= 1 ? 0u : m == 2 ? 1u : 2u);
}
}  // namespace detail

template <class Step, class After>
inline cudaError_t capture_switch(cudaGraph_t graph, cudaStream_t stream, cudaStream_t inner, const Report* report, const int* rows, const Step& step, const After& after) {
    cudaGraphConditionalHandle handle;
    cudaError_t e = cudaGraphConditionalHandleCreate(&handle, graph, 0, 0);
    if (e != cudaSuccess) return e;
    if ((e = cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)) != cudaSuccess) return e;
    e = launch(detail::decide_kernel<>, dim3(1), dim3(1), 0, stream, false, report, rows, handle);
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = handle, p.conditional.type = cudaGraphCondTypeSwitch, p.conditional.size = 3;
    cudaStreamCaptureStatus status;
    cudaGraph_t same = nullptr;
    const cudaGraphNode_t* in_front = nullptr;
    cudaGraphNode_t node = nullptr;
    std::size_t count = 0;
#if CUDART_VERSION >= 13000
    if (e == cudaSuccess) e = cudaStreamGetCaptureInfo(stream, &status, nullptr, &same, &in_front, nullptr, &count);
    if (e == cudaSuccess) e = cudaGraphAddNode(&node, graph, in_front, nullptr, count, &p);
    if (e == cudaSuccess) e = cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies);
#else
    if (e == cudaSuccess) e = cudaStreamGetCaptureInfo(stream, &status, nullptr, &same, &in_front, &count);
    if (e == cudaSuccess) e = cudaGraphAddNode(&node, graph, in_front, count, &p);
    if (e == cudaSuccess) e = cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies);
#endif
    if (e == cudaSuccess) e = after(stream);
    const cudaError_t ended = cudaStreamEndCapture(stream, &same);
    if (e == cudaSuccess) e = ended;
    for (int m = 0; m < 3 && e == cudaSuccess; ++m) {
        if ((e = cudaStreamBeginCaptureToGraph(inner, p.conditional.phGraph_out[m], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)) != cudaSuccess) return e;
        e = step(m + 1, inner);
        const cudaError_t done = cudaStreamEndCapture(inner, &same);
        if (e == cudaSuccess) e = done;
    }
    return e;
}

}  // namespace strata::cuda::sm120_v3::nemo_draft
