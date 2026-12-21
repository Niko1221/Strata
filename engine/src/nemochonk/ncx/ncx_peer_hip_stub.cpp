// ncx_peer_hip_stub.cpp - the two-GPU EP-2 peer mode (ncx_peer.cu) uses CUDA PTX (system-scope release/acquire, %globaltimer, host-pinned mailboxes polled from kernels)
// and is not part of the HIP build. This stub keeps ncx linking: init() fails with a clear message, so --peer-device reports it and the engine runs on one card.
#include "ncx_peer.hpp"

namespace ncx {

bool peer_plan_owner(const Pack&, const uint64_t[2], double, PeerPlan&, std::string& err) {
    err = "two-GPU expert parallelism (--peer-device) is not available in the HIP build";
    return false;
}

bool peer_plan_pool(const Pack&, uint64_t, PeerPlan&, std::string& err) {
    err = "--peer-pool requires CUDA";
    return false;
}
bool PeerExperts::load_peer_only(const Pack&, const PeerPlan&, std::string& err) {
    err = "--peer-pool requires CUDA";
    return false;
}

PeerExperts::~PeerExperts() {}
bool PeerExperts::init(const Pack&, int, int, int, bool, std::string& err, bool) {
    err = "two-GPU expert parallelism (--peer-device) is not available in the HIP build";
    return false;
}
void PeerExperts::begin_token(int, float, cudaStream_t, int) {}
size_t PeerExperts::peer_free_bytes() const { return 0; }
bool PeerExperts::load_shards(const Pack&, const PeerPlan&, ExpDesc*&, std::string& err) {
    err = "two-GPU expert parallelism (--peer-device) is not available in the HIP build";
    return false;
}
void PeerExperts::combine_accum(int, int, const int32_t*, const float*, float*, bool, cudaStream_t) {}
void PeerExperts::dispatch(int, int, const int32_t*, const __nv_bfloat16*, float, cudaStream_t, const float*) {}
void PeerExperts::run_local(int, int, const int32_t*, const __nv_bfloat16*, float, const uint8_t*, ExpertScratch&, cudaStream_t) {}
void PeerExperts::finish(int, int, const int32_t*, const float*, const ExpertScratch&, __nv_bfloat16*, cudaStream_t) {}
void PeerExperts::run_cpu(int, int, const int32_t*, const __nv_bfloat16*, ExpertScratch&, cudaStream_t, float, const uint8_t*) {}
void PeerExperts::stage_request(int, int, const int32_t*, cudaStream_t) {}
void PeerExperts::stage_finish(int, int, const int32_t*, ExpertScratch&, cudaStream_t, float, const uint8_t*) {}

}  // namespace ncx
