// src/core/kv_pool.cpp - --kv-pool implementation.
#include "strata/core/kv_pool.hpp"

#include "strata/core/layer.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

struct Cursor {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <class T> T* take(uint64_t count) {
        used = align_up(used, 256);
        T* p = reinterpret_cast<T*>(base + used);
        used += count * sizeof(T);
        return p;
    }
};

KvPoolManager* g_active_pool = nullptr;
int g_init_owner = -1;
bool g_init_lean = false;

}  // namespace

void kv_pool_set_active(KvPoolManager* mgr) { g_active_pool = mgr; }
KvPoolManager* kv_pool_active() { return g_active_pool; }
void kv_pool_set_init_context(int owner, bool batch_lean) {
    g_init_owner = owner;
    g_init_lean = batch_lean;
}
int kv_pool_init_owner() { return g_init_owner; }
bool kv_pool_init_lean() { return g_init_lean; }

KvPoolManager::~KvPoolManager() { shutdown(); }

bool KvPoolManager::init(const ModelGeometry& g, const KvPoolConfig& cfg, std::string& err) {
    shutdown();
    if (!cfg.enabled) return true;
    if (!vmm_available() || vmm_granularity() == 0) {
        err = "kv-pool requires CUDA VMM support on this device";
        return false;
    }
    if (cfg.max_owners < 1 || cfg.max_owners > strata::kernels::kKvSharedMaxOwners) {
        err = "kv-pool: max_owners out of range";
        return false;
    }
    if (cfg.kv_resident_cells <= 0) {
        err = "kv-pool currently requires --kv-resident > 0";
        return false;
    }
    g_ = g;
    cfg_ = cfg;
    sh_ = strata::kernels::qsa_real_shapes();
    sh_.n_head = g.n_head;
    sh_.n_head_kv = g.n_head_kv;
    sh_.head_dim = g.head_dim;
    sh_.n_rot = g.n_rot;
    sh_.idx_n_head = g.idx_q_heads;
    sh_.idx_dim = g.idx_key_dim;
    sh_.idx_block = g.idx_block;
    sh_.idx_top_k = g.idx_top_k;

    n_qsa_ = g.n_qsa_layers();
    n_gdn_ = g.n_gdn_layers();
    if (n_qsa_ <= 0) {
        err = "kv-pool: model has no QSA layers";
        return false;
    }
    if (cfg_.budget_tokens <= 0) cfg_.budget_tokens = cfg_.max_cells;
    if (cfg_.slab_tokens <= 0) cfg_.slab_tokens = 2048;

    // Ensure slab_blocks is a power of 2 >= 64.
    int64_t sb = std::max<int64_t>(64, cfg_.slab_tokens / sh_.page_size);
    int32_t shift = 0;
    while ((1ll << shift) < sb) ++shift;
    slab_shift_ = shift;
    slab_blocks_ = 1ll << shift;
    slab_mask_ = (int32_t) (slab_blocks_ - 1);
    cfg_.slab_tokens = slab_blocks_ * sh_.page_size;

    n_pages_ = (cfg_.max_cells + sh_.page_size - 1) / sh_.page_size;
    const int64_t res_cells = std::max<int64_t>(cfg_.kv_resident_cells, qsa_kv_resident_min());
    n_slots_ = (res_cells + sh_.page_size - 1) / sh_.page_size;
    const int64_t sel_cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, sh_);
    const int64_t min_row_slots = (sel_cap + sh_.page_size - 1) / sh_.page_size + 2;
    if (n_slots_ < 1024 || n_slots_ < min_row_slots) {
        err = "kv-pool: --kv-resident is too small to hold a single query row or resolve block";
        return false;
    }
    if (n_slots_ >= n_pages_) {
        err = "kv-pool: --kv-resident must be smaller than --max-context";
        return false;
    }
    pooled_rows_ = cfg_.max_cells / sh_.idx_block + 2;
    max_slabs_per_owner_ = (n_pages_ + slab_blocks_ - 1) / slab_blocks_;
    if (cfg_.budget_tokens < cfg_.slab_tokens) {
        err = "kv-pool: --kv-pool-tokens (" + std::to_string(cfg_.budget_tokens) +
              ") must be at least one slab (" + std::to_string(cfg_.slab_tokens) + " tokens)";
        return false;
    }
    budget_slabs_ = (cfg_.budget_tokens + cfg_.slab_tokens - 1) / cfg_.slab_tokens;

    vmm_gran_ = vmm_granularity();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    gdn_bytes_ = (uint64_t) n_gdn_ * gdn_floats * sizeof(float);
    gdn_vmm_bytes_ = align_up(gdn_bytes_, vmm_gran_);
    gdn_vmm_chunks_ = (int64_t) (gdn_vmm_bytes_ / vmm_gran_);
    idx_layer_va_bytes_ = align_up((uint64_t) pooled_rows_ * (uint64_t) sh_.idx_dim * sizeof(float), vmm_gran_);

    // Compute per-block run sizes matching kv_stream.cu::runs_of.
    const uint64_t blk_rows = (uint64_t) (sh_.n_head_kv * sh_.page_size);
    if (cfg_.kv_format == strata::kernels::kKvHybrid) {
        run_count_ = 3;
        run_block_bytes_[0] = blk_rows * (uint64_t) sh_.head_dim;
        run_block_bytes_[1] = blk_rows * (uint64_t) (sh_.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        run_block_bytes_[2] = blk_rows * strata::kernels::kv_q4_bytes_per_head((int) sh_.head_dim);
    } else if (cfg_.kv_format == strata::kernels::kKvQ4) {
        run_count_ = 2;
        run_block_bytes_[0] = blk_rows * strata::kernels::kv_q4_bytes_per_head((int) sh_.head_dim);
        run_block_bytes_[1] = run_block_bytes_[0];
    } else if (cfg_.kv_format == strata::kernels::kKvInt8) {
        run_count_ = 4;
        run_block_bytes_[0] = blk_rows * (uint64_t) sh_.head_dim;
        run_block_bytes_[1] = blk_rows * (uint64_t) sh_.head_dim;
        run_block_bytes_[2] = blk_rows * (uint64_t) (sh_.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        run_block_bytes_[3] = run_block_bytes_[2];
    } else if (cfg_.kv_format == strata::kernels::kKvF16) {
        run_count_ = 2;
        run_block_bytes_[0] = blk_rows * (uint64_t) sh_.head_dim * 2;
        run_block_bytes_[1] = run_block_bytes_[0];
    } else {
        err = "kv-pool: unsupported kv_format (" + std::to_string(cfg_.kv_format) + ")";
        return false;
    }
    slab_layer_bytes_ = 0;
    for (int a = 0; a < run_count_; ++a)
        slab_layer_bytes_ = align_up(slab_layer_bytes_ + (uint64_t) slab_blocks_ * run_block_bytes_[a], 256);
    slab_bundle_bytes_ = (uint64_t) n_qsa_ * slab_layer_bytes_;

    // Compute VRAM VMM chunk budget (for idx_pooled + gdn_state across active owners).
    const int64_t budget_blocks = (cfg_.budget_tokens + sh_.idx_block - 1) / sh_.idx_block;
    const int64_t idx_rows_budget = std::min<int64_t>(pooled_rows_, budget_blocks + 2);
    const int64_t idx_chunks_per_layer =
        (int64_t) (((uint64_t) idx_rows_budget * (uint64_t) sh_.idx_dim * sizeof(float) + vmm_gran_ - 1) / vmm_gran_);
    const int64_t idx_chunks_full = n_qsa_ * idx_chunks_per_layer;
    const int64_t n_batch = std::max<int64_t>(1, cfg_.max_owners - 1);
    const int64_t single_full = idx_chunks_full + gdn_vmm_chunks_;
    const int64_t env_mib = []() -> int64_t {
        const char* e = std::getenv("STRATA_KV_POOL_VRAM_MIB");
        return e && e[0] ? std::atoll(e) : 0;
    }();
    if (cfg_.vmm_budget_chunks > 0) {
        budget_vmm_chunks_ = cfg_.vmm_budget_chunks;
    } else if (env_mib > 0) {
        budget_vmm_chunks_ = std::max<int64_t>(single_full, ((uint64_t) env_mib << 20) / vmm_gran_);
    } else {
        // Monotonic VMM budget: never shrinks as budget_tokens grows, capped at 240 chunks (480 MiB)
        // for large pools unless single_full itself requires more.
        const int64_t full_need = idx_chunks_full + std::min<int64_t>(n_batch, 4) * gdn_vmm_chunks_;
        budget_vmm_chunks_ = std::max<int64_t>(single_full, std::min<int64_t>(full_need, 240));
    }

    // 1. Allocate ONE shared resident VRAM KV pool + SharedKvStreamMap per QSA layer,
    // plus a tiny zero-copy mapped per-owner host overflow array shared across layers.
    if (cudaHostAlloc((void**) &h_overflow_,
                      (size_t) strata::kernels::kKvSharedMaxOwners * sizeof(int32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        h_overflow_ == nullptr ||
        cudaHostGetDevicePointer((void**) &d_overflow_, h_overflow_, 0) != cudaSuccess || d_overflow_ == nullptr) {
        (void) cudaGetLastError();
        err = "kv-pool: cudaHostAlloc failed for overflow flag";
        shutdown();
        return false;
    }
    for (int ow = 0; ow < strata::kernels::kKvSharedMaxOwners; ++ow) h_overflow_[ow] = 0;

    layers_.resize((size_t) n_qsa_);
    shared_resident_vram_bytes_ = 0;
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        SharedLayer& L = layers_[(size_t) qi];
        uint64_t total = 0;
        for (int a = 0; a < run_count_; ++a)
            total = align_up(total + (uint64_t) n_slots_ * run_block_bytes_[a], 256);
        total = align_up(total + strata::kernels::kv_shared_map_bytes(n_slots_) + 8 * 256, 256);
        if (cudaMalloc(&L.vram_buf, (size_t) total) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "kv-pool: cudaMalloc failed for shared resident VRAM KV pool";
            shutdown();
            return false;
        }
        L.vram_bytes = total;
        shared_resident_vram_bytes_ += total;
        cudaMemset(L.vram_buf, 0, (size_t) total);

        Cursor c{(uint8_t*) L.vram_buf};
        const uint64_t vrows = (uint64_t) n_slots_ * (uint64_t) sh_.n_head_kv * (uint64_t) sh_.page_size;
        if (cfg_.kv_format == strata::kernels::kKvHybrid) {
            L.k_q = c.take<int8_t>(vrows * (uint64_t) sh_.head_dim);
            L.k_scale = c.take<uint16_t>(vrows * (uint64_t) (sh_.head_dim / strata::kernels::KV_Q8_GROUP));
            L.v_q4 = c.take<uint8_t>(vrows * strata::kernels::kv_q4_bytes_per_head((int) sh_.head_dim));
        } else if (cfg_.kv_format == strata::kernels::kKvQ4) {
            const uint64_t q4r = strata::kernels::kv_q4_bytes_per_head((int) sh_.head_dim);
            L.k_q4 = c.take<uint8_t>(vrows * q4r);
            L.v_q4 = c.take<uint8_t>(vrows * q4r);
        } else if (cfg_.kv_format == strata::kernels::kKvInt8) {
            L.k_q = c.take<int8_t>(vrows * (uint64_t) sh_.head_dim);
            L.v_q = c.take<int8_t>(vrows * (uint64_t) sh_.head_dim);
            L.k_scale = c.take<uint16_t>(vrows * (uint64_t) (sh_.head_dim / strata::kernels::KV_Q8_GROUP));
            L.v_scale = c.take<uint16_t>(vrows * (uint64_t) (sh_.head_dim / strata::kernels::KV_Q8_GROUP));
        } else {
            L.k_pool = c.take<uint16_t>(vrows * (uint64_t) sh_.head_dim);
            L.v_pool = c.take<uint16_t>(vrows * (uint64_t) sh_.head_dim);
        }
        L.map = strata::kernels::SharedKvStreamMap{};
        L.map.slot_owner = c.take<int32_t>((uint64_t) n_slots_);
        L.map.slot_block = c.take<int32_t>((uint64_t) n_slots_);
        L.map.slot_stamp = c.take<int32_t>((uint64_t) n_slots_);
        L.map.slot_ref = c.take<int32_t>((uint64_t) n_slots_);
        L.map.miss_owner = c.take<int32_t>((uint64_t) n_slots_);
        L.map.miss_block = c.take<int32_t>((uint64_t) n_slots_);
        L.map.miss_slot = c.take<int32_t>((uint64_t) n_slots_);
        L.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
        L.map.host_overflow = d_overflow_;
        L.map.n_blocks = n_pages_;
        L.map.n_slots = n_slots_;
        L.map.n_owners = cfg_.max_owners;
        L.map.slab_blocks_shift = slab_shift_;
        L.map.slab_blocks_mask = slab_mask_;
    }

    // 2. Reserve fixed VAs (GDN + idx_pooled) and tiny device slab tables for each owner (0 physical VRAM/RAM yet!).
    owners_.clear();
    owners_.reserve((size_t) cfg_.max_owners);
    for (int ow = 0; ow < cfg_.max_owners; ++ow) {
        owners_.push_back(std::make_unique<OwnerState>());
        OwnerState& O = *owners_.back();
        if (gdn_vmm_bytes_ > 0 && !O.gdn_vmm.reserve(gdn_vmm_bytes_)) {
            err = "kv-pool: VmmBlock reserve failed for gdn_state";
            shutdown();
            return false;
        }
        O.idx_vmm.reserve((size_t) n_qsa_);
        O.d_slabs.assign((size_t) n_qsa_, nullptr);
        O.h_slab_buf.assign((size_t) (n_qsa_ * max_slabs_per_owner_), strata::kernels::KvHostSlab{});
        O.bundles.assign((size_t) max_slabs_per_owner_, nullptr);
        const size_t total_tbytes = (size_t) (n_qsa_ * max_slabs_per_owner_) * sizeof(strata::kernels::KvHostSlab);
        if (cudaMalloc(&O.d_slab_buf, total_tbytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "kv-pool: cudaMalloc failed for host slab table";
            shutdown();
            return false;
        }
        cudaMemset(O.d_slab_buf, 0, total_tbytes);
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            auto vr = std::make_unique<VmmRange>();
            if (!vr->reserve(idx_layer_va_bytes_)) {
                err = "kv-pool: VmmRange reserve failed for idx_pooled";
                shutdown();
                return false;
            }
            O.idx_vmm.push_back(std::move(vr));
            O.d_slabs[(size_t) qi] = O.d_slab_buf + qi * max_slabs_per_owner_;
            layers_[(size_t) qi].map.owner_slabs[ow] = O.d_slabs[(size_t) qi];
        }
    }

    init_ = true;
    std::fprintf(stderr,
                 "strata kv-pool: ON (owners=%d, budget=%lld tokens = %lld host slabs of %lld tokens [%.2f GiB max RAM], "
                 "shared VRAM resident=%lld cells [%.1f MiB], VMM budget=%lld chunks [%.0f MiB for idx_pooled + gdn_state])\n",
                 cfg_.max_owners, (long long) (budget_slabs_ * cfg_.slab_tokens), (long long) budget_slabs_,
                 (long long) cfg_.slab_tokens, (double) (budget_slabs_ * slab_bundle_bytes_) / 1073741824.0,
                 (long long) (n_slots_ * sh_.page_size), (double) shared_resident_vram_bytes_ / 1048576.0,
                 (long long) budget_vmm_chunks_, (double) (budget_vmm_chunks_ * vmm_gran_) / 1048576.0);
    return true;
}

void KvPoolManager::shutdown() {
    if (!owners_.empty()) {
        cudaDeviceSynchronize();
        for (int ow = 0; ow < (int) owners_.size(); ++ow) {
            OwnerState& O = *owners_[(size_t) ow];
            for (SlabBundle*& b : O.bundles) {
                if (b != nullptr) { free_bundle(b); b = nullptr; }
            }
            O.gdn_vmm.release();
            for (auto& r : O.idx_vmm) if (r) r->release();
            if (O.d_slab_buf != nullptr) { cudaFree(O.d_slab_buf); O.d_slab_buf = nullptr; }
            O.d_slabs.clear();
        }
        owners_.clear();
    }
    for (auto& L : layers_) {
        if (L.vram_buf != nullptr) { cudaFree(L.vram_buf); L.vram_buf = nullptr; }
    }
    layers_.clear();
    if (h_overflow_ != nullptr) {
        cudaFreeHost(h_overflow_);
        h_overflow_ = nullptr;
        d_overflow_ = nullptr;
    }
    used_slabs_ = 0;
    used_vmm_chunks_ = 0;
    shared_resident_vram_bytes_ = 0;
    init_ = false;
}

bool KvPoolManager::attach_qsa(int owner, int qi, QsaState& st, std::string& err) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners || qi < 0 || qi >= n_qsa_) {
        err = "kv-pool: attach_qsa out of range";
        return false;
    }
    SharedLayer& L = layers_[(size_t) qi];
    OwnerState& O = *owners_[(size_t) owner];
    st.kv_pooled = true;
    st.kv_owner = owner;
    st.kv_layer_idx = qi;
    st.shared_map = &L.map;

    st.k_pool = L.k_pool;
    st.v_pool = L.v_pool;
    st.k_q = L.k_q;
    st.v_q = L.v_q;
    st.k_scale = L.k_scale;
    st.v_scale = L.v_scale;
    st.k_q4 = L.k_q4;
    st.v_q4 = L.v_q4;

    st.idx_pooled = reinterpret_cast<float*>(O.idx_vmm[(size_t) qi]->base());
    st.idx_pooled_allocation = st.idx_pooled;
    st.idx_pooled_allocation_bytes = (size_t) idx_layer_va_bytes_;

    st.host = strata::kernels::KvHostPools{};
    st.host.slabs = O.d_slabs[(size_t) qi];
    st.host.cpu_slabs = O.h_slab_buf.data() + (size_t) qi * (size_t) max_slabs_per_owner_;
    st.host.slab_blocks_shift = slab_shift_;
    st.host.slab_blocks_mask = slab_mask_;
    st.host_cpu_base = nullptr;
    st.host_device_base = nullptr;
    st.host_allocation_bytes = 0;

    L.map.page_tables[owner] = st.page_table;
    // Also mirror the ctl pointer into st.map so legacy counter checks don't crash if touched.
    st.map = strata::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = n_pages_;
    st.map.n_slots = n_slots_;
    st.map.ctl = L.map.ctl;
    return true;
}

bool KvPoolManager::attach_gdn(int owner, SessionState& ss, std::string& err) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners) {
        err = "kv-pool: attach_gdn out of range";
        return false;
    }
    OwnerState& O = *owners_[(size_t) owner];
    ss.gdn_state = reinterpret_cast<float*>(O.gdn_vmm.base());
    ss.kv_pooled = true;
    ss.kv_owner = owner;
    O.gdn_attached = true;
    return true;
}

void KvPoolManager::reset_all_resident(void* stream) {
    if (!init_) return;
    if (h_overflow_ != nullptr) {
        for (int ow = 0; ow < strata::kernels::kKvSharedMaxOwners; ++ow) h_overflow_[ow] = 0;
    }
    for (int64_t qi = 0; qi < n_qsa_; ++qi)
        strata::kernels::kv_stream_shared_reset(layers_[(size_t) qi].map, stream);
}

KvPoolNeed KvPoolManager::compute_need(int owner, int64_t need_tokens) const {
    KvPoolNeed n{};
    if (!init_ || owner < 0 || owner >= cfg_.max_owners) return n;
    const OwnerState& O = *owners_[(size_t) owner];
    const int64_t toks = std::clamp<int64_t>(need_tokens, 1, cfg_.max_cells);
    const int64_t t_slabs = std::min<int64_t>(max_slabs_per_owner_, (toks + cfg_.slab_tokens - 1) / cfg_.slab_tokens);
    const int64_t need_blocks = (toks + sh_.idx_block - 1) / sh_.idx_block;
    const int64_t rows = std::min<int64_t>(pooled_rows_, need_blocks + 2);
    const int64_t t_idx = (int64_t) (((uint64_t) rows * (uint64_t) sh_.idx_dim * sizeof(float) + vmm_gran_ - 1) / vmm_gran_);

    n.target_slabs = std::max<int64_t>(O.slabs_mapped, t_slabs);
    n.target_idx_chunks_per_layer = std::max<int64_t>(O.idx_chunks, t_idx);
    n.need_gdn = !O.gdn_vmm.mapped() && gdn_vmm_bytes_ > 0;
    n.extra_slabs = n.target_slabs - O.slabs_mapped;
    n.extra_vmm_chunks = (n.need_gdn ? gdn_vmm_chunks_ : 0) + (n.target_idx_chunks_per_layer - O.idx_chunks) * n_qsa_;
    return n;
}

bool KvPoolManager::can_fit(int owner, int64_t need_tokens) const {
    if (!init_) return false;
    const KvPoolNeed n = compute_need(owner, need_tokens);
    return used_slabs_ + n.extra_slabs <= budget_slabs_ && used_vmm_chunks_ + n.extra_vmm_chunks <= budget_vmm_chunks_;
}

bool KvPoolManager::can_ever_fit(int64_t need_tokens) const {
    if (!init_) return false;
    const int64_t toks = std::clamp<int64_t>(need_tokens, 1, cfg_.max_cells);
    const int64_t t_slabs = std::min<int64_t>(max_slabs_per_owner_, (toks + cfg_.slab_tokens - 1) / cfg_.slab_tokens);
    const int64_t need_blocks = (toks + sh_.idx_block - 1) / sh_.idx_block;
    const int64_t rows = std::min<int64_t>(pooled_rows_, need_blocks + 2);
    const int64_t t_idx = (int64_t) (((uint64_t) rows * (uint64_t) sh_.idx_dim * sizeof(float) + vmm_gran_ - 1) / vmm_gran_);
    const int64_t t_vmm = (gdn_vmm_bytes_ > 0 ? gdn_vmm_chunks_ : 0) + t_idx * n_qsa_;
    return t_slabs <= budget_slabs_ && t_vmm <= budget_vmm_chunks_;
}

bool KvPoolManager::consume_overflow_owner(int owner) {
    if (!init_ || h_overflow_ == nullptr || owner < 0 || owner >= cfg_.max_owners) return false;
    // Debug/test fault injection (0 overhead when unset): inject one overflow for a specific owner
    // after STRATA_DBG_KVPOOL_OVERFLOW_AFTER checks on that owner.
    static const int dbg_ow = [] {
        const char* e = std::getenv("STRATA_DBG_KVPOOL_OVERFLOW_OWNER");
        return e && e[0] ? std::atoi(e) : -1;
    }();
    if (dbg_ow >= 0 && owner == dbg_ow) {
        static int dbg_rem = [] {
            const char* e = std::getenv("STRATA_DBG_KVPOOL_OVERFLOW_AFTER");
            return e && e[0] ? std::max(1, std::atoi(e)) : 1;
        }();
        static bool dbg_fired = false;
        if (!dbg_fired && --dbg_rem <= 0) {
            dbg_fired = true;
            h_overflow_[owner] = 1;
        }
    }
    volatile int32_t* p = h_overflow_ + owner;
    if (*p == 0) return false;
    *p = 0;
    return true;
}

uint32_t KvPoolManager::consume_overflow_mask() {
    if (!init_ || h_overflow_ == nullptr) return 0u;
    uint32_t mask = 0u;
    for (int ow = 0; ow < cfg_.max_owners; ++ow) {
        if (consume_overflow_owner(ow)) mask |= (1u << ow);
    }
    return mask;
}

void KvPoolManager::reset_owner_for_reuse(int owner, int64_t keep_tokens, void* stream) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners) return;
    if (h_overflow_ != nullptr) h_overflow_[owner] = 0;
    OwnerState& O = *owners_[(size_t) owner];
    // 1. Invalidate resident VRAM entries for this owner so stale blocks from the old conversation are never hit.
    if (O.resident_dirty) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi)
            strata::kernels::kv_stream_shared_invalidate_owner(layers_[(size_t) qi].map, owner, stream);
        O.resident_dirty = false;
    }
    const int64_t toks = std::clamp<int64_t>(keep_tokens, 1, cfg_.max_cells);
    const int64_t want_slabs = std::min<int64_t>(max_slabs_per_owner_, (toks + cfg_.slab_tokens - 1) / cfg_.slab_tokens);
    const int64_t need_blocks = (toks + sh_.idx_block - 1) / sh_.idx_block;
    const int64_t rows = std::min<int64_t>(pooled_rows_, need_blocks + 2);
    const int64_t want_idx =
        (int64_t) (((uint64_t) rows * (uint64_t) sh_.idx_dim * sizeof(float) + vmm_gran_ - 1) / vmm_gran_);
    const bool trim_slabs = O.slabs_mapped > want_slabs;
    const bool trim_idx = O.idx_chunks > want_idx;
    if (!trim_slabs && !trim_idx) {
        if (O.slabs_mapped > 0 || O.idx_chunks > 0 || O.gdn_vmm.mapped()) O.resident_dirty = true;
        return;
    }
    // Synchronize before freeing excess slabs or unmapping excess VMM chunks.
    cudaDeviceSynchronize();
    if (trim_slabs) {
        for (int64_t si = want_slabs; si < O.slabs_mapped; ++si) {
            free_bundle(O.bundles[(size_t) si]);
            O.bundles[(size_t) si] = nullptr;
            for (int64_t qi = 0; qi < n_qsa_; ++qi)
                O.h_slab_buf[(size_t) (qi * max_slabs_per_owner_ + si)] = strata::kernels::KvHostSlab{};
        }
        used_slabs_ -= (O.slabs_mapped - want_slabs);
        O.slabs_mapped = want_slabs;
        std::string dummy;
        (void) upload_owner_slab_tables(owner, dummy, stream);
        cudaStreamSynchronize((cudaStream_t) stream);
    }
    if (trim_idx) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            VmmRange& r = *O.idx_vmm[(size_t) qi];
            for (int64_t c = want_idx; c < O.idx_chunks; ++c) {
                vmm_chunk_free(r.unmap(c));
            }
        }
        used_vmm_chunks_ -= (O.idx_chunks - want_idx) * n_qsa_;
        O.idx_chunks = want_idx;
    }
    if (O.slabs_mapped > 0 || O.idx_chunks > 0 || O.gdn_vmm.mapped()) O.resident_dirty = true;
}

KvPoolManager::SlabBundle* KvPoolManager::alloc_bundle(std::string& err) {
    uint8_t* h = nullptr;
    uint8_t* d = nullptr;
    if (host_alloc_guarded((void**) &h, slab_bundle_bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        h == nullptr) {
        (void) cudaGetLastError();
        err = "kv-pool: cudaHostAlloc failed for host KV slab bundle";
        return nullptr;
    }
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess || d == nullptr) {
        (void) cudaGetLastError();
        cudaFreeHost(h);
        err = "kv-pool: cudaHostGetDevicePointer failed for host KV slab bundle";
        return nullptr;
    }
    auto* b = new SlabBundle();
    b->cpu_base = h;
    b->dev_base = d;
    b->total_bytes = (size_t) slab_bundle_bytes_;
    b->layer_slabs.resize((size_t) n_qsa_);
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        uint64_t off = (uint64_t) qi * slab_layer_bytes_;
        strata::kernels::KvHostSlab hs{};
        for (int a = 0; a < run_count_; ++a) {
            hs.p[a] = d + off;
            off = align_up(off + (uint64_t) slab_blocks_ * run_block_bytes_[a], 256);
        }
        b->layer_slabs[(size_t) qi] = hs;
    }
    return b;
}

void KvPoolManager::free_bundle(SlabBundle* b) {
    if (!b) return;
    if (b->cpu_base) cudaFreeHost(b->cpu_base);
    delete b;
}

bool KvPoolManager::upload_owner_slab_tables(int owner, std::string& err, void* stream) {
    OwnerState& O = *owners_[(size_t) owner];
    const size_t total_tbytes = O.h_slab_buf.size() * sizeof(strata::kernels::KvHostSlab);
    if (cudaMemcpyAsync(O.d_slab_buf, O.h_slab_buf.data(), total_tbytes, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "kv-pool: cudaMemcpyAsync failed updating host slab table";
        return false;
    }
    return true;
}

void KvPoolManager::recount_usage() {
    int64_t slabs = 0;
    int64_t vmm = 0;
    for (const auto& up : owners_) {
        if (!up) continue;
        slabs += up->slabs_mapped;
        if (up->gdn_vmm.mapped()) vmm += gdn_vmm_chunks_;
        for (const auto& vr : up->idx_vmm) {
            if (vr) vmm += vr->mapped_count();
        }
    }
    used_slabs_ = slabs;
    used_vmm_chunks_ = vmm;
}

bool KvPoolManager::ensure_owner(int owner, int64_t need_tokens, std::string& err, bool gdn_zero, void* stream) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners) {
        err = "kv-pool: ensure_owner invalid owner";
        return false;
    }
    const KvPoolNeed n = compute_need(owner, need_tokens);
    if (n.extra_slabs == 0 && n.extra_vmm_chunks == 0) return true;
    if (used_slabs_ + n.extra_slabs > budget_slabs_ || used_vmm_chunks_ + n.extra_vmm_chunks > budget_vmm_chunks_) {
        err = "kvpool full";
        return false;
    }

    OwnerState& O = *owners_[(size_t) owner];
    const int64_t old_slabs = O.slabs_mapped;
    const int64_t old_idx = O.idx_chunks;
    const bool mapped_gdn_now = n.need_gdn;

    auto rollback = [&]() {
        cudaStreamSynchronize((cudaStream_t) stream);
        // Undo any newly allocated host bundles.
        for (int64_t si = old_slabs; si < O.slabs_mapped; ++si) {
            free_bundle(O.bundles[(size_t) si]);
            O.bundles[(size_t) si] = nullptr;
            for (int64_t qi = 0; qi < n_qsa_; ++qi)
                O.h_slab_buf[(size_t) (qi * max_slabs_per_owner_ + si)] = strata::kernels::KvHostSlab{};
        }
        if (O.slabs_mapped > old_slabs) {
            std::string dummy;
            (void) upload_owner_slab_tables(owner, dummy, stream);
            cudaStreamSynchronize((cudaStream_t) stream);
            O.slabs_mapped = old_slabs;
        }
        // Undo any newly mapped idx_pooled VMM chunks (including any partial layer mappings).
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            for (int64_t c = old_idx; c < O.idx_vmm[(size_t) qi]->chunks(); ++c) {
                if (O.idx_vmm[(size_t) qi]->mapped(c)) {
                    vmm_chunk_free(O.idx_vmm[(size_t) qi]->unmap(c));
                }
            }
        }
        O.idx_chunks = old_idx;
        // Undo newly mapped GDN VMM block.
        if (mapped_gdn_now && O.gdn_vmm.mapped()) {
            vmm_chunk_free(O.gdn_vmm.unmap());
        }
        recount_usage();
    };

    // 1. Map GDN state VMM block if needed.
    if (mapped_gdn_now) {
        if (!O.gdn_vmm.map(0)) {
            err = "kv-pool: VMM allocation failed for gdn_state";
            rollback();
            return false;
        }
        used_vmm_chunks_ += gdn_vmm_chunks_;
        if (gdn_zero) cudaMemsetAsync(O.gdn_vmm.base(), 0, (size_t) gdn_bytes_, (cudaStream_t) stream);
    }

    // 2. Map newly needed idx_pooled VMM chunks across all QSA layers and zero them.
    if (n.target_idx_chunks_per_layer > old_idx) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            VmmRange& r = *O.idx_vmm[(size_t) qi];
            if (!r.map_range(old_idx, n.target_idx_chunks_per_layer, []() { return (VmmChunk) 0; })) {
                err = "kv-pool: VMM allocation failed for idx_pooled";
                rollback();
                return false;
            }
            used_vmm_chunks_ += (n.target_idx_chunks_per_layer - old_idx);
            const uint64_t off = (uint64_t) old_idx * vmm_gran_;
            const uint64_t len = (uint64_t) (n.target_idx_chunks_per_layer - old_idx) * vmm_gran_;
            cudaMemsetAsync(r.base() + off, 0, (size_t) len, (cudaStream_t) stream);
        }
        O.idx_chunks = n.target_idx_chunks_per_layer;
    }

    // 3. Allocate newly needed host KV slab bundles and update device slab tables.
    if (n.target_slabs > old_slabs) {
        for (int64_t si = old_slabs; si < n.target_slabs; ++si) {
            SlabBundle* b = alloc_bundle(err);
            if (!b) {
                rollback();
                return false;
            }
            O.bundles[(size_t) si] = b;
            for (int64_t qi = 0; qi < n_qsa_; ++qi)
                O.h_slab_buf[(size_t) (qi * max_slabs_per_owner_ + si)] = b->layer_slabs[(size_t) qi];
            ++O.slabs_mapped;
            ++used_slabs_;
        }
        if (!upload_owner_slab_tables(owner, err, stream)) {
            rollback();
            return false;
        }
    }
    // Synchronize the setup stream so non-blocking engine/verifier/prefill streams observe
    // zeroed VMM chunks and updated device slab tables before launching graph/kernel work.
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "kv-pool: ensure_owner stream synchronize failed";
        rollback();
        return false;
    }
    O.resident_dirty = true;
    return true;
}

int64_t KvPoolManager::release_owner(int owner, void* stream) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners) return 0;
    if (h_overflow_ != nullptr) h_overflow_[owner] = 0;
    OwnerState& O = *owners_[(size_t) owner];
    const bool had_any = O.slabs_mapped > 0 || O.idx_chunks > 0 || O.gdn_vmm.mapped();
    if (!had_any && !O.resident_dirty) return 0;
    // Invalidate resident VRAM entries for this owner first so no stale page_table entries survive.
    if (O.resident_dirty) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi)
            strata::kernels::kv_stream_shared_invalidate_owner(layers_[(size_t) qi].map, owner, stream);
        O.resident_dirty = false;
    }
    if (!had_any) return 0;

    // Ensure no in-flight kernel reads VMM pages or pinned slabs before unmapping/freeing.
    cudaDeviceSynchronize();

    const int64_t freed_slabs = O.slabs_mapped;
    if (O.slabs_mapped > 0) {
        for (int64_t si = 0; si < O.slabs_mapped; ++si) {
            free_bundle(O.bundles[(size_t) si]);
            O.bundles[(size_t) si] = nullptr;
            for (int64_t qi = 0; qi < n_qsa_; ++qi)
                O.h_slab_buf[(size_t) (qi * max_slabs_per_owner_ + si)] = strata::kernels::KvHostSlab{};
        }
        used_slabs_ -= O.slabs_mapped;
        O.slabs_mapped = 0;
        if (O.d_slab_buf != nullptr && !O.h_slab_buf.empty()) {
            (void) cudaMemsetAsync(O.d_slab_buf, 0,
                                   O.h_slab_buf.size() * sizeof(strata::kernels::KvHostSlab),
                                   (cudaStream_t) stream);
        }
    }
    if (O.idx_chunks > 0) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            VmmRange& r = *O.idx_vmm[(size_t) qi];
            for (int64_t c = 0; c < O.idx_chunks; ++c) {
                vmm_chunk_free(r.unmap(c));
            }
        }
        used_vmm_chunks_ -= O.idx_chunks * n_qsa_;
        O.idx_chunks = 0;
    }
    if (O.gdn_vmm.mapped()) {
        vmm_chunk_free(O.gdn_vmm.unmap());
        used_vmm_chunks_ -= gdn_vmm_chunks_;
    }
    return freed_slabs;
}

bool KvPoolManager::transfer_owner(int from_owner, int to_owner, int64_t keep_tokens, std::string& err, void* stream) {
    if (!init_ || from_owner < 0 || from_owner >= cfg_.max_owners || to_owner < 0 || to_owner >= cfg_.max_owners) {
        err = "kv-pool: transfer_owner invalid owner";
        return false;
    }
    if (from_owner == to_owner) return true;

    // Synchronize once before touching VMM mappings or freeing to_owner's old slabs.
    cudaDeviceSynchronize();

    OwnerState& F = *owners_[(size_t) from_owner];
    OwnerState& T = *owners_[(size_t) to_owner];

    // Release any existing resources on to_owner first (only if non-empty).
    if (T.slabs_mapped > 0 || T.idx_chunks > 0 || T.gdn_vmm.mapped() || T.resident_dirty) {
        (void) release_owner(to_owner, stream);
    }

    const int64_t toks = std::clamp<int64_t>(keep_tokens, 1, cfg_.max_cells);
    const int64_t keep_slabs = std::min<int64_t>(F.slabs_mapped, (toks + cfg_.slab_tokens - 1) / cfg_.slab_tokens);
    const int64_t keep_blocks = (toks + sh_.page_size - 1) / sh_.page_size;
    const int64_t idx_rows = std::min<int64_t>(pooled_rows_, (toks + sh_.idx_block - 1) / sh_.idx_block + 2);
    const int64_t keep_idx = std::min<int64_t>(
        F.idx_chunks, (int64_t) (((uint64_t) idx_rows * (uint64_t) sh_.idx_dim * sizeof(float) + vmm_gran_ - 1) / vmm_gran_));

    auto fail_cleanup = [&]() {
        // On any partial transfer failure, release all VMM chunks & slabs from both owners and recount ground truth
        // so zero physical VMM handles or pinned slabs can ever leak.
        for (int ow : {from_owner, to_owner}) {
            OwnerState& O = *owners_[(size_t) ow];
            for (int64_t qi = 0; qi < n_qsa_; ++qi) {
                strata::kernels::kv_stream_shared_invalidate_owner(layers_[(size_t) qi].map, ow, stream);
            }
            O.resident_dirty = false;
            if (O.d_slab_buf != nullptr && !O.h_slab_buf.empty()) {   // (no device table may point at the freed slabs)
                (void) cudaMemsetAsync(O.d_slab_buf, 0, O.h_slab_buf.size() * sizeof(strata::kernels::KvHostSlab),
                                       (cudaStream_t) stream);
            }
        }
        cudaStreamSynchronize((cudaStream_t) stream);
        for (int ow : {from_owner, to_owner}) {
            OwnerState& O = *owners_[(size_t) ow];
            for (SlabBundle*& b : O.bundles) {
                if (b != nullptr) { free_bundle(b); b = nullptr; }
            }
            std::fill(O.h_slab_buf.begin(), O.h_slab_buf.end(), strata::kernels::KvHostSlab{});
            O.slabs_mapped = 0;
            for (int64_t qi = 0; qi < n_qsa_; ++qi) {
                VmmRange& r = *O.idx_vmm[(size_t) qi];
                for (int64_t c = 0; c < r.chunks(); ++c) {
                    if (r.mapped(c)) vmm_chunk_free(r.unmap(c));
                }
            }
            O.idx_chunks = 0;
            if (O.gdn_vmm.mapped()) vmm_chunk_free(O.gdn_vmm.unmap());
        }
        recount_usage();
    };

    // Debug/test fault injection (off unless STRATA_DBG_KVPOOL_FAIL_TRANSFER=N is explicitly set).
    static int dbg_fail_transfer = [] {
        const char* e = std::getenv("STRATA_DBG_KVPOOL_FAIL_TRANSFER");
        return e && e[0] ? std::atoi(e) : 0;
    }();
    if (dbg_fail_transfer > 0) {
        --dbg_fail_transfer;
        fail_cleanup();
        err = "kv-pool: injected transfer_owner failure (STRATA_DBG_KVPOOL_FAIL_TRANSFER)";
        return false;
    }

    // 1. Transfer GDN VMM physical handle (zero copy!).
    if (F.gdn_vmm.mapped()) {
        const VmmChunk h = F.gdn_vmm.unmap();
        if (h == 0 || !T.gdn_vmm.map(h)) {
            if (h != 0) vmm_chunk_free(h);
            fail_cleanup();
            err = "kv-pool: transfer_owner failed remapping gdn_state";
            return false;
        }
    }

    // 2. Transfer idx_pooled VMM handles [0, keep_idx) (zero copy!) and free any excess >= keep_idx.
    if (F.idx_chunks > 0) {
        std::vector<VmmChunk> moved((size_t) keep_idx, 0);
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            VmmRange& fr = *F.idx_vmm[(size_t) qi];
            VmmRange& tr = *T.idx_vmm[(size_t) qi];
            for (int64_t c = 0; c < keep_idx; ++c) moved[(size_t) c] = fr.unmap(c);
            for (int64_t c = keep_idx; c < F.idx_chunks; ++c) {
                vmm_chunk_free(fr.unmap(c));
                --used_vmm_chunks_;
            }
            if (keep_idx > 0 && !tr.map_existing_run(0, keep_idx, moved.data())) {
                for (VmmChunk h : moved) vmm_chunk_free(h);
                fail_cleanup();
                err = "kv-pool: transfer_owner failed remapping idx_pooled";
                return false;
            }
        }
        F.idx_chunks = 0;
        T.idx_chunks = keep_idx;
    }

    // 3. Transfer host KV slab bundles [0, keep_slabs) (zero copy!) and free excess >= keep_slabs.
    const int64_t old_f_slabs = F.slabs_mapped;
    if (old_f_slabs > 0) {
        for (int64_t si = 0; si < keep_slabs; ++si) {
            T.bundles[(size_t) si] = F.bundles[(size_t) si];
            F.bundles[(size_t) si] = nullptr;
            for (int64_t qi = 0; qi < n_qsa_; ++qi) {
                const size_t idx = (size_t) (qi * max_slabs_per_owner_ + si);
                T.h_slab_buf[idx] = T.bundles[(size_t) si]->layer_slabs[(size_t) qi];
                F.h_slab_buf[idx] = strata::kernels::KvHostSlab{};
            }
        }
        for (int64_t si = keep_slabs; si < old_f_slabs; ++si) {
            free_bundle(F.bundles[(size_t) si]);
            F.bundles[(size_t) si] = nullptr;
            for (int64_t qi = 0; qi < n_qsa_; ++qi)
                F.h_slab_buf[(size_t) (qi * max_slabs_per_owner_ + si)] = strata::kernels::KvHostSlab{};
            --used_slabs_;
        }
        F.slabs_mapped = 0;
        T.slabs_mapped = keep_slabs;
        if (F.d_slab_buf != nullptr && !F.h_slab_buf.empty()) {
            (void) cudaMemsetAsync(F.d_slab_buf, 0,
                                   F.h_slab_buf.size() * sizeof(strata::kernels::KvHostSlab),
                                   (cudaStream_t) stream);
        }
        if (!upload_owner_slab_tables(to_owner, err, stream)) {
            fail_cleanup();
            return false;
        }
    }

    // 4. Transfer shared VRAM resident KV ownership (zero PCIe misses after handoff!).
    for (int64_t qi = 0; qi < n_qsa_; ++qi)
        strata::kernels::kv_stream_shared_transfer_owner(layers_[(size_t) qi].map, from_owner, to_owner, keep_blocks,
                                                         stream);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        fail_cleanup();
        err = "kv-pool: transfer_owner stream synchronize failed";
        return false;
    }
    F.resident_dirty = false;
    T.resident_dirty = true;

    return true;
}

bool KvPoolManager::gdn_mapped(int owner) const {
    return init_ && owner >= 0 && owner < cfg_.max_owners && owners_[(size_t) owner]->gdn_vmm.mapped();
}
int64_t KvPoolManager::idx_chunks_mapped(int owner) const {
    return (init_ && owner >= 0 && owner < cfg_.max_owners) ? owners_[(size_t) owner]->idx_chunks : 0;
}
int64_t KvPoolManager::host_slabs_mapped(int owner) const {
    return (init_ && owner >= 0 && owner < cfg_.max_owners) ? owners_[(size_t) owner]->slabs_mapped : 0;
}

const strata::kernels::SharedKvStreamMap* KvPoolManager::shared_map(int qi) const {
    if (!init_ || qi < 0 || qi >= n_qsa_) return nullptr;
    return &layers_[(size_t) qi].map;
}

strata::kernels::QsaAttnPools KvPoolManager::shared_vram_pools(int qi, int32_t* page_table) const {
    strata::kernels::QsaAttnPools p{};
    if (!init_ || qi < 0 || qi >= n_qsa_) return p;
    const SharedLayer& L = layers_[(size_t) qi];
    p.page_table = page_table;
    p.k_pool = L.k_pool;
    p.v_pool = L.v_pool;
    p.k_q = L.k_q;
    p.v_q = L.v_q;
    p.k_scale = L.k_scale;
    p.v_scale = L.v_scale;
    p.k_q4 = L.k_q4;
    p.v_q4 = L.v_q4;
    return p;
}

strata::kernels::KvStreamCounters KvPoolManager::aggregate_stream_counters() const {
    strata::kernels::KvStreamCounters tot{};
    if (!init_) return tot;
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        const auto c = strata::kernels::kv_stream_shared_counters(layers_[(size_t) qi].map);
        tot.misses += c.misses;
        tot.lookups += c.lookups;
        tot.calls += c.calls;
        tot.overflow = tot.overflow || c.overflow;
        tot.overflow_count += c.overflow_count;
    }
    return tot;
}

KvPoolStats KvPoolManager::stats() const {
    KvPoolStats s{};
    s.used_slabs = used_slabs_;
    s.budget_slabs = budget_slabs_;
    s.slab_tokens = cfg_.slab_tokens;
    s.used_vmm_chunks = used_vmm_chunks_;
    s.budget_vmm_chunks = budget_vmm_chunks_;
    s.used_host_bytes = (uint64_t) used_slabs_ * slab_bundle_bytes_;
    s.budget_host_bytes = (uint64_t) budget_slabs_ * slab_bundle_bytes_;
    s.used_vram_vmm_bytes = (uint64_t) used_vmm_chunks_ * vmm_gran_;
    s.budget_vram_vmm_bytes = (uint64_t) budget_vmm_chunks_ * vmm_gran_;
    s.shared_resident_vram_bytes = shared_resident_vram_bytes_;
    s.preemptions = preemptions_;
    s.idle_evictions = idle_evictions_;
    s.admission_waits = admission_waits_;
    return s;
}

bool KvPoolManager::owner_host_kv_spans(int owner, int qi, int64_t n_blocks, int run_idx, size_t bytes,
                                        std::vector<HostKvSpan>& out) const {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners || qi < 0 || qi >= n_qsa_ || run_idx < 0 ||
        run_idx >= run_count_)
        return false;
    const OwnerState& O = *owners_[(size_t) owner];
    const uint64_t bsz = run_block_bytes_[run_idx];
    if (bytes > (uint64_t) n_blocks * bsz) return false;
    size_t done = 0;
    for (int64_t b = 0; b < n_blocks && done < bytes;) {
        const int64_t si = b >> slab_shift_;
        const int64_t lb = b & slab_mask_;
        if (si >= O.slabs_mapped || !O.bundles[(size_t) si]) return false;
        const int64_t run = std::min<int64_t>(n_blocks - b, slab_blocks_ - lb);
        const size_t chunk = std::min<size_t>(bytes - done, (size_t) ((uint64_t) run * bsz));
        const SlabBundle* sb = O.bundles[(size_t) si];
        const uintptr_t off = (uintptr_t) (sb->layer_slabs[(size_t) qi].p[run_idx] - sb->dev_base);
        out.push_back({sb->cpu_base + off + (size_t) ((uint64_t) lb * bsz), chunk});
        done += chunk;
        b += run;
    }
    return true;
}

bool KvPoolManager::copy_owner_host_kv_out(int owner, int qi, int64_t n_blocks, int run_idx, uint8_t* dst_host,
                                           size_t bytes) const {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners || qi < 0 || qi >= n_qsa_ || run_idx < 0 ||
        run_idx >= run_count_)
        return false;
    const OwnerState& O = *owners_[(size_t) owner];
    const uint64_t bsz = run_block_bytes_[run_idx];
    if (bytes > (uint64_t) n_blocks * bsz) return false;
    size_t done = 0;
    for (int64_t b = 0; b < n_blocks && done < bytes;) {
        const int64_t si = b >> slab_shift_;
        const int64_t lb = b & slab_mask_;
        if (si >= O.slabs_mapped || !O.bundles[(size_t) si]) return false;
        const int64_t run = std::min<int64_t>(n_blocks - b, slab_blocks_ - lb);
        const size_t chunk = std::min<size_t>(bytes - done, (size_t) ((uint64_t) run * bsz));
        // Compute CPU pointer from bundle cpu_base + offset of dev ptr from dev_base.
        const SlabBundle* sb = O.bundles[(size_t) si];
        const uintptr_t off = (uintptr_t) (sb->layer_slabs[(size_t) qi].p[run_idx] - sb->dev_base);
        std::memcpy(dst_host + done, sb->cpu_base + off + (size_t) ((uint64_t) lb * bsz), chunk);
        done += chunk;
        b += run;
    }
    return true;
}

bool KvPoolManager::copy_owner_host_kv_in(int owner, int qi, int64_t n_blocks, int run_idx, const uint8_t* src_host,
                                          size_t bytes) {
    if (!init_ || owner < 0 || owner >= cfg_.max_owners || qi < 0 || qi >= n_qsa_ || run_idx < 0 ||
        run_idx >= run_count_)
        return false;
    const OwnerState& O = *owners_[(size_t) owner];
    const uint64_t bsz = run_block_bytes_[run_idx];
    if (bytes > (uint64_t) n_blocks * bsz) return false;
    size_t done = 0;
    for (int64_t b = 0; b < n_blocks && done < bytes;) {
        const int64_t si = b >> slab_shift_;
        const int64_t lb = b & slab_mask_;
        if (si >= O.slabs_mapped || !O.bundles[(size_t) si]) return false;
        const int64_t run = std::min<int64_t>(n_blocks - b, slab_blocks_ - lb);
        const size_t chunk = std::min<size_t>(bytes - done, (size_t) ((uint64_t) run * bsz));
        const SlabBundle* sb = O.bundles[(size_t) si];
        const uintptr_t off = (uintptr_t) (sb->layer_slabs[(size_t) qi].p[run_idx] - sb->dev_base);
        std::memcpy(sb->cpu_base + off + (size_t) ((uint64_t) lb * bsz), src_host + done, chunk);
        done += chunk;
        b += run;
    }
    return true;
}

}  // namespace strata::core
