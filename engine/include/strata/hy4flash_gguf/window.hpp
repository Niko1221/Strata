#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash {
// Fixed addresses and capacities: graph topology never depends on routed IDs.
constexpr int kWindowTokens = 8;
constexpr int kWindowTopK = 16;
constexpr int kWindowEntries = kWindowTokens * kWindowTopK;
constexpr int kWindowStage = 32;
constexpr int kWindowBatches = (kWindowEntries + kWindowStage - 1) / kWindowStage;
struct alignas(64) WindowMailbox {
    volatile uint32_t request=0, plan_ready=0, done=0, error=0;
    /// Rewrite #4: GPU-authored all-hit fast epoch; when fast_epoch == request, GPU skips host plan/DMA waits.
    volatile uint32_t fast_epoch=0;
    /// C10: GPU-authored partial-hit Tier-0 epoch; when tier0_dev_epoch == request, GPU runs ph=0 Tier-0 hits immediately without waiting on plan_ready!
    volatile uint32_t tier0_dev_epoch=0;
    volatile uint32_t ready[kWindowBatches]={}, consumed[kWindowBatches]={};
    volatile uint32_t cpu_input_ready=0, cpu_ready=0;
    /// Device clock cycles THIS LAYER's kernels spent stalled: [0] on the staged PCIe experts, [1] on the
    /// CPU's rows. A branch whose work overlapped the GPU's own costs nothing here, which is the whole
    /// point - a host-side duration cannot tell an overlapped copy from one the GPU waited out.
    volatile unsigned long long stall[2]={};
    uint32_t cpu_mask[kWindowTokens]={};
    int32_t ids[kWindowEntries]={};
    // Phase zero is resident; subsequent phases own at most 32 distinct misses.
    int32_t index[kWindowBatches+1][kWindowEntries]={};
};
struct WindowExperts {
    WindowMailbox* mailbox=nullptr;
    int32_t* index=nullptr;
    void* gate=nullptr; void* up=nullptr; void* down=nullptr;
    std::size_t gate_stride=0, up_stride=0, down_stride=0;
    float* cpu_input=nullptr;
    const float* cpu_parts=nullptr;
    void* scratch=nullptr;
    int tokens=0;
    // Plan 3 T3: optional second group half (B) for staggered dual-group verify.
    WindowMailbox* mailbox_b=nullptr;
    int32_t* index_b=nullptr;
    float* cpu_input_b=nullptr;
    const float* cpu_parts_b=nullptr;
    int stagger_mid=0;   ///< 0 = single group (default), >0 = group A is [0..stagger_mid), group B is [stagger_mid..tokens)
    // Rewrite #4 + #520: device-side resident slot map for this layer (Region 0 permanent_alloc slots only).
    const int32_t* device_slot_of=nullptr;
    int n_expert=0;
    int permanent_slots=0;
    unsigned long long* fast_counter=nullptr; ///< device counter for Rewrite #4 all-hit mailbox skips
    unsigned long long* tier0_counter=nullptr; ///< device counter for C10 zero-doorbell partial-hit Tier-0 layers
};

// CPU context for draft experts placed in host RAM.
struct alignas(64) DraftMailbox {
    volatile uint32_t request=0, input_ready=0, done=0, error=0;
    int32_t ids[kWindowTopK]={};
};
struct DraftExperts {
    DraftMailbox* mailbox=nullptr;   ///< device address of the mapped host mailbox
    float* input=nullptr;            ///< [expert_dim] mapped host, written by the publish kernel
    const float* parts=nullptr;      ///< [top_k, expert_dim] mapped host, written by the CPU
};


}
