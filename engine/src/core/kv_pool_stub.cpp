// src/core/kv_pool_stub.cpp - Unloaded no-op implementation of kv_pool.hpp and kv_stream_shared_* for backends
// that do not compile src/core/kv_pool.cpp / src/kernels/cuda/kv_stream.cu (Metal, CPU-only builds).
#include "strata/core/kv_pool.hpp"

namespace strata::core {

KvPoolManager::~KvPoolManager() = default;

bool KvPoolManager::init(const ModelGeometry&, const KvPoolConfig&, std::string& err) {
    err = "kv-pool: --kv-pool is only supported on CUDA/HIP builds";
    return false;
}

void KvPoolManager::shutdown() { init_ = false; }

bool KvPoolManager::attach_qsa(int, int, QsaState&, std::string& err) {
    err = "kv-pool: unavailable on this backend";
    return false;
}

bool KvPoolManager::attach_gdn(int, SessionState&, std::string& err) {
    err = "kv-pool: unavailable on this backend";
    return false;
}

void KvPoolManager::reset_all_resident(void*) {}

KvPoolNeed KvPoolManager::compute_need(int, int64_t) const { return {}; }
bool KvPoolManager::can_fit(int, int64_t) const { return false; }
bool KvPoolManager::can_ever_fit(int64_t) const { return false; }
void KvPoolManager::reset_owner_for_reuse(int, int64_t, void*) {}
bool KvPoolManager::consume_overflow_owner(int) { return false; }
uint32_t KvPoolManager::consume_overflow_mask() { return 0; }

bool KvPoolManager::ensure_owner(int, int64_t, std::string& err, bool, void*) {
    err = "kv-pool: unavailable on this backend";
    return false;
}

int64_t KvPoolManager::release_owner(int, void*) { return 0; }

bool KvPoolManager::transfer_owner(int, int, int64_t, std::string& err, void*) {
    err = "kv-pool: unavailable on this backend";
    return false;
}

bool KvPoolManager::gdn_mapped(int) const { return false; }
int64_t KvPoolManager::idx_chunks_mapped(int) const { return 0; }
int64_t KvPoolManager::host_slabs_mapped(int) const { return 0; }

const strata::kernels::SharedKvStreamMap* KvPoolManager::shared_map(int) const { return nullptr; }
strata::kernels::QsaAttnPools KvPoolManager::shared_vram_pools(int, int32_t*) const { return {}; }
strata::kernels::KvStreamCounters KvPoolManager::aggregate_stream_counters() const { return {}; }
KvPoolStats KvPoolManager::stats() const { return {}; }

bool KvPoolManager::owner_host_kv_spans(int, int, int64_t, int, size_t, std::vector<HostKvSpan>&) const {
    return false;
}
bool KvPoolManager::copy_owner_host_kv_out(int, int, int64_t, int, uint8_t*, size_t) const { return false; }
bool KvPoolManager::copy_owner_host_kv_in(int, int, int64_t, int, const uint8_t*, size_t) { return false; }

KvPoolManager::SlabBundle* KvPoolManager::alloc_bundle(std::string& err) {
    err = "kv-pool: unavailable on this backend";
    return nullptr;
}
void KvPoolManager::free_bundle(SlabBundle*) {}
bool KvPoolManager::upload_owner_slab_tables(int, std::string& err, void*) {
    err = "kv-pool: unavailable on this backend";
    return false;
}
void KvPoolManager::recount_usage() {}

void kv_pool_set_active(KvPoolManager*) {}
KvPoolManager* kv_pool_active() { return nullptr; }
void kv_pool_set_init_context(int, bool) {}
int kv_pool_init_owner() { return -1; }
bool kv_pool_init_lean() { return false; }

}  // namespace strata::core

namespace strata::kernels {

void kv_stream_shared_reset(const SharedKvStreamMap&, void*) {}
void kv_stream_shared_invalidate_owner(const SharedKvStreamMap&, int, void*) {}
void kv_stream_shared_transfer_owner(const SharedKvStreamMap&, int, int, int64_t, void*) {}
void kv_stream_resolve_shared(const SharedKvResolve&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, void*) {}
KvStreamCounters kv_stream_shared_counters(const SharedKvStreamMap&) { return {}; }

}  // namespace strata::kernels
