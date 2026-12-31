// SPDX-License-Identifier: MIT
// xe2_stream.hpp - the GPU's side of experts that do not fit into VRAM: a launch that notes which experts a step has used, and the SYCL queues behind ExpertCache (xe2_stream_core.hpp).
//
//   ExpertStream s(chain, copies, shape, ram, slots);                        // ram: USM host memory, shape.bytes() per expert, layer by layer.  Its table s.table(layer) goes into Moe3Layer
//   ExpertCache<ExpertStream> cache(s, layers * experts, slots);             // s.wait(cache.fill({...})) for a good start
//   every step:  the chain, with the router's lists (RouterArgs::ids, offsets) going to s.ids(layer), s.offsets(layer), and as the last launch  note_usage(q, s.usage(...));
//                cache.pump(s.seen(), s.now());                              // on the CPU, between two steps.  Nothing waits
#pragma once
#include "xe2_moe3.hpp"
#include "xe2_stream_core.hpp"

#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {

/// sizes of an expert, the same for all layers.  The three matrices lie one behind the other
struct ExpertShape {
    int layers, experts; size_t gate, down;                              // weight_bytes<F>(H, D), weight_bytes<FD>(R, H)
    static constexpr size_t round(size_t n) { return (n + 63) / 64 * 64; }
    constexpr size_t up_at() const { return round(gate); } constexpr size_t down_at() const { return 2 * round(gate); } constexpr size_t bytes() const { return 2 * round(gate) + round(down); }
};
/// a step number of its own, see tick_thread
struct Tick { static constexpr bool kStateful = true; int32_t* step; void operator()(sycl::nd_item<1>) const SYCL_ESIMD_KERNEL { tick_thread(step); } };
sycl::event note_usage(sycl::queue& q, const UsageArgs& a, const std::vector<sycl::event>& deps = {});

/// the memory and the queues.  An object belongs to one thread of the CPU
class ExpertStream {
public:
    /// chain: the in-order queue of the steps.  copies: another in-order queue of the same context, for the copy engine.  entries: experts per layer and step at most, router_entries(M, E, top)
    ExpertStream(sycl::queue& chain, sycl::queue& copies, const ExpertShape& s, const uint8_t* ram, int slots, int entries); ~ExpertStream();
    ExpertStream(const ExpertStream&) = delete;
    const Moe3Expert* table(int layer) const { return table_ + (size_t) layer * s_.experts; }                                    // for Moe3Layer::of
    int32_t* ids(int layer) const { return ids_ + (size_t) layer * entries_; } int32_t* offsets(int layer) const { return offsets_ + (size_t) layer * (entries_ + 1); }                      // for RouterArgs
    int32_t* spare_tokens() const { return spare_; } float* spare_weights() const { return reinterpret_cast<float*>(spare_); }    // RouterArgs wants all four lists.  tokens: at most 512
    UsageArgs usage(const int32_t* step, int tokens) const { return {ids_, offsets_, step, seen_, s_.layers, s_.experts, entries_, tokens}; }
    /// what the GPU has noted, as far as it has arrived here.  Asks for the next copy
    const uint32_t* seen(); uint32_t now() const { return now_; }
    // ---- for ExpertCache
    uint64_t point(int expert, int slot); uint64_t copy(int slot, int expert); bool done(uint64_t ticket);
    void wait(const std::vector<uint64_t>& tickets);
    const uint8_t* ram(int expert) const { return ram_ + (size_t) expert * s_.bytes(); } uint8_t* slot(int i) const { return vram_ + (size_t) i * s_.bytes(); }
private:
    Moe3Expert entry(const uint8_t* p) const { return {p, p + s_.up_at(), p + s_.down_at(), nullptr}; }
    static constexpr int kTickets = 4096;                                // more than can be on their way
    sycl::queue chain_, copies_; ExpertShape s_; const uint8_t* ram_; uint8_t* vram_; Moe3Expert *table_, *notes_; int32_t *ids_, *offsets_, *spare_; uint32_t *seen_, *here_; int slots_, entries_; std::vector<sycl::event> event_, filled_; std::vector<uint8_t> open_;      // filled_: the last copy into each slot
     uint64_t next_ = 0; sycl::event asked_; bool asking_ = false; uint32_t now_ = 0; std::vector<uint32_t> last_;
};
}  // namespace strata::xe2
