#pragma once
#include <cuda_runtime.h>
namespace glimmer {
// Own one instance per device/bucket. Capture, replay and destroy on owning device.
class Graph {
    cudaGraphExec_t exec{};
public:
    Graph()=default;
    Graph(const Graph&)=delete;
    Graph& operator=(const Graph&)=delete;
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);}
    template<class F> cudaError_t capture(cudaStream_t stream,F enqueue) {
        if(exec || !stream)return cudaErrorInvalidValue;
        auto rc=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
        if(rc!=cudaSuccess)return rc;
        cudaGraph_t graph{};
        try { rc=enqueue(stream); }
        catch(...){cudaStreamEndCapture(stream,&graph);if(graph)cudaGraphDestroy(graph);throw;}
        auto end=cudaStreamEndCapture(stream,&graph);
        if(rc==cudaSuccess)rc=end;
        if(rc==cudaSuccess)rc=cudaGraphInstantiate(&exec,graph,0);
        if(graph)cudaGraphDestroy(graph);
        return rc;
    }
    cudaError_t replay(cudaStream_t stream)const {
        return exec?cudaGraphLaunch(exec,stream):cudaErrorInvalidValue;
    }
};
}
