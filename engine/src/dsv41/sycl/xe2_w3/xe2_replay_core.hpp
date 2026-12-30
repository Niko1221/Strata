// SPDX-License-Identifier: MIT
// xe2_replay_core.hpp - the parts of recorded command lists that need no SYCL: arguments from memory, the mailbox, and the structures of Level Zero that xe2_replay.dp.cpp fills in.
#pragma once
#include "xe2_core.hpp"

#include <cstddef>
#include <vector>

namespace strata::xe2 {

/// The arguments of a kernel from device memory.  A handful of small loads, answered by L1 for all threads but the first
template <class A> XE2_FN A args_from(const A* p) { static_assert(std::is_trivially_copyable_v<A>); A a = *p; return a; }

/// what the host tells the recorded kernels about a token
struct Note { int32_t v[16]; };
constexpr int kMailSlots = 8; static_assert((kMailSlots & (kMailSlots - 1)) == 0, "the counters run over");
struct MailBox { const Note* host; Note* now; uint32_t* seen; uint32_t pad[10]; };                             // host: [kMailSlots] in host memory; now: the note of the token that is running; seen: how many were fetched
/// the host's side: which slot is free
struct MailRing {
    uint32_t posted = 0, settled = 0;                                    // notes written; notes whose tokens are known to be done
    bool full() const { return posted - settled == kMailSlots - 1; }     // then the GPU has to finish first
    int take() { return (int) (posted++ % kMailSlots); }
    void drained() { settled = posted; }
};
#if defined(STRATA_XE2_HOST_MODEL)
XE2_FN es::simd<int32_t, 16> ld_note(const Note* p) { return ld_stream<int32_t, 16, 64>(reinterpret_cast<const uint8_t*>(p)); }
#else
/// past all caches of the GPU: the host writes there
XE2_FN es::simd<int32_t, 16> ld_note(const Note* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<64>}; return es::block_load<int32_t, 16>(reinterpret_cast<const int32_t*>(p), h);
}
#endif
/// the first launch of a chain, one thread: the next note
XE2_FN void fetch_note(const MailBox& b) {
    const uint32_t n = ld_stream<uint32_t, 1, 4>(reinterpret_cast<const uint8_t*>(b.seen))[0];
    st<int32_t, 16>(reinterpret_cast<uint8_t*>(b.now), ld_note(b.host + n % kMailSlots)); st<uint32_t, 1>(reinterpret_cast<uint8_t*>(b.seen), es::simd<uint32_t, 1>(n + 1));
}

// ---------------------------------------------------------------------------------------------------- Level Zero, as its specification lays it out.  `kind` is the structure's type number
namespace l0 {
using Handle = void*; using Result = uint32_t;
struct ListDesc { uint32_t kind = 0xf; const void* next = nullptr; uint32_t ordinal = 0, flags = 0; };          // ze_command_list_desc_t
struct Flagged { uint32_t kind; const void* next; uint32_t flags; };                                             // the descriptors of the mutable command list extension that hold flags only
struct ArgDesc { uint32_t kind; const void* next; uint64_t command; uint32_t index; size_t size; const void* value; };                 // its new value of a kernel argument
struct GroupCount { uint32_t x, y, z; };                                                                         // ze_group_count_t
struct GroupProps { uint32_t kind = 6; void* next = nullptr; uint32_t flags = 0; size_t fill = 0; uint32_t queues = 0; };              // ze_command_queue_group_properties_t
struct Extension { char name[256]; uint32_t version; };                                                          // ze_driver_extension_properties_t
constexpr uint32_t kInOrder = 1u << 3, kCompute = 1u, kIndirect = 7u /* host, device, shared */, kArguments = 1u;
constexpr uint32_t kMutableExp = 0x00020016, kMutableExt = 0x0002004F;   // type numbers: + 0 command list, + 1 command, + 2 update, + 3 argument.  The extension exists under two names with different numbers
static_assert(sizeof(void*) == 8 && sizeof(ListDesc) == 24 && sizeof(Flagged) == 24 && sizeof(ArgDesc) == 48 && sizeof(GroupCount) == 12 && sizeof(GroupProps) == 40 && sizeof(Extension) == 260);
static_assert(offsetof(ListDesc, ordinal) == 16 && offsetof(Flagged, flags) == 16 && offsetof(ArgDesc, command) == 16 && offsetof(ArgDesc, index) == 24 && offsetof(ArgDesc, size) == 32 && offsetof(ArgDesc, value) == 40 && offsetof(GroupProps, fill) == 24);
/// chains several changes into one update.  values[j]: the new pointer for changes[j]
inline Flagged chain_changes(std::vector<ArgDesc>& changes, const std::vector<const void*>& values, uint32_t kinds) {
    for (size_t j = 0; j < changes.size(); ++j) { changes[j].value = &values[j]; changes[j].next = j + 1 < changes.size() ? &changes[j + 1] : nullptr; }
    return {kinds + 2, changes.data(), 0};
}
}  // namespace l0

}  // namespace strata::xe2
