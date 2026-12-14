// src/image/dit/qi21_dit_stream.cu - see include/strata/image/qi21_dit_stream.hpp.
//
// The mechanism is the text encoder's (src/image/te/qwen3vl_te.cu): two pinned 32 MiB chunks carry the mapped file's
// bytes to the device on a copy stream; a block's copy waits for the compute stream to leave its slot, and the compute
// stream waits for the copy before it reads the slot.  The host copy into a chunk is split over threads, so the
// mapped pages fault in in parallel (RAM page cache; cold pages are SSD reads).
#include "strata/image/qi21_dit_stream.hpp"

#include "strata/image/te_dequant.hpp"

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "strata/hip_compat/cuda_runtime.h"
#else
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::image {
namespace {

constexpr size_t PIN_CHUNK = 32u << 20;
constexpr double RESIDENT_MIN_GIB = 14.0;   // cards with at least this much TOTAL memory keep the DiT resident

#define DS_CUDA(x)                                                                                         \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) return std::string("qi21_dit_stream: ") + #x + ": " + cudaGetErrorString(e_); \
    } while (0)

}  // namespace

struct DitStreamer {
    bool streamed = false;
    int slots = 0, res_blocks = 0;   // res_blocks: the first blocks live in d_res (IMG-RESBLOCKS)
    size_t slot_bytes = 0, resident_bytes = 0, res_bytes = 0;   // res_bytes: the non-block (compact) part
    std::vector<std::vector<DitStreamItem>> blocks;
    std::vector<DitStreamItem> resident;
    std::vector<size_t> block_base;
    int device = 0;
    cudaStream_t compute = nullptr, copy = nullptr;
    uint8_t* d_res = nullptr;
    uint8_t* d_slots = nullptr;
    uint8_t* pinned[2] = {nullptr, nullptr};
    cudaEvent_t pin_ev[2] = {nullptr, nullptr}, up_ev[8] = {}, done_ev[8] = {};   // one pair per slot
    int pin_next = 0;
    size_t blocks_copied = 0, bytes_copied = 0;
};

namespace {

// host -> device through the pinned chunks, async on `copy`
std::string upload(DitStreamer* s, uint8_t* dst, const uint8_t* src, size_t n) {
    for (size_t done = 0; done < n;) {
        const int b = s->pin_next;
        s->pin_next ^= 1;
        DS_CUDA(cudaEventSynchronize(s->pin_ev[b]));
        const size_t c = std::min(PIN_CHUNK, n - done);
        const int nt = std::max(1, std::min<int>(8, (int) (c >> 20)));
        std::vector<std::thread> pool;
        const size_t part = (c + (size_t) nt - 1) / (size_t) nt;
        for (int t = 0; t < nt; ++t) {
            const size_t a = (size_t) t * part, e = std::min(c, a + part);
            if (a < e) pool.emplace_back([=] { std::memcpy(s->pinned[b] + a, src + done + a, e - a); });
        }
        for (auto& th : pool) th.join();
        DS_CUDA(cudaMemcpyAsync(dst + done, s->pinned[b], c, cudaMemcpyHostToDevice, s->copy));
        DS_CUDA(cudaEventRecord(s->pin_ev[b], s->copy));
        done += c;
    }
    return std::string();
}

}  // namespace

DitStreamer* dit_streamer_open(const std::vector<std::vector<DitStreamItem>>& blocks,
                               const std::vector<DitStreamItem>& resident, size_t resident_bytes, size_t slot_bytes,
                               int device, void* compute_stream, const char* mode, double budget_gib,
                               std::string* err) {
    auto* s = new DitStreamer();
    s->blocks = blocks;
    s->resident = resident;
    s->compute = static_cast<cudaStream_t>(compute_stream);
    size_t free_b = 0, total_b = 0;
    if (device >= 0) cudaSetDevice(device);
    cudaGetDevice(&s->device);
    cudaMemGetInfo(&free_b, &total_b);
    const std::string m = mode ? mode : "auto";
    if (m == "streamed") s->streamed = true;
    else if (m == "resident") s->streamed = false;
    else s->streamed = total_b / 1073741824.0 < RESIDENT_MIN_GIB;   // never free memory, as the encoder decides it
    s->slot_bytes = slot_bytes;
    s->res_bytes = (resident_bytes + 255) / 256 * 256;
    if (s->streamed) {
        if (const char* v = std::getenv("STRATA_DIT_RESIDENT_BLOCKS")) {
            int rb = std::atoi(v);
            s->res_blocks = std::max(0, std::min(rb, (int) blocks.size()));
        }
    }
    // resident mode lays the blocks out compactly after the non-block weights; streamed may pin the first blocks
    s->resident_bytes = s->streamed ? s->res_bytes + (size_t) s->res_blocks * slot_bytes
                                    : s->res_bytes + (size_t) blocks.size() * slot_bytes;
    if (s->streamed) {
        // the most slots the budget allows (the budget is the streamed buffers' own, not the whole card)
        const double budget = budget_gib > 0 ? budget_gib * 1073741824.0 : 6.0 * 1073741824.0;
        const size_t room = budget > (double) resident_bytes ? (size_t) (budget - (double) resident_bytes) : 0;
        int n = slot_bytes ? (int) (room / slot_bytes) : 0;
        n = std::max(2, std::min(6, n));   // IMG-SLOTS: 6 slots win on the PCIe-bound 768 run, neutral at 512
        if (const char* v = std::getenv("STRATA_DIT_SLOTS")) {   // IMG-SLOTS: an explicit override inside the budget
            const int want = std::atoi(v);
            const int cap = slot_bytes ? std::max(2, std::min(8, (int) (room / slot_bytes))) : n;
            if (want >= 2 && want <= cap) n = want;
        }
        s->slots = n;
    }
    auto fail = [&](const std::string& what) -> DitStreamer* {
        if (err) *err = what;
        dit_streamer_close(s);
        return nullptr;
    };
    if (s->streamed) {
        if (cudaStreamCreateWithFlags(&s->copy, cudaStreamNonBlocking) != cudaSuccess)
            return fail("qi21_dit_stream: cudaStreamCreate");
    } else {
        s->copy = s->compute;                         // resident: the uploads go on the compute stream, as before
    }
    for (int b = 0; b < 2; ++b) {
        if (cudaMallocHost((void**) &s->pinned[b], PIN_CHUNK) != cudaSuccess) return fail("qi21_dit_stream: cudaMallocHost");
        if (cudaEventCreateWithFlags(&s->pin_ev[b], cudaEventDisableTiming) != cudaSuccess)
            return fail("qi21_dit_stream: event");
    }
    for (int b = 0; b < std::min(8, std::max(2, s->slots)); ++b) {
        if (cudaEventCreateWithFlags(&s->up_ev[b], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s->done_ev[b], cudaEventDisableTiming) != cudaSuccess)
            return fail("qi21_dit_stream: event");
    }
    if (cudaMalloc((void**) &s->d_res, s->resident_bytes) != cudaSuccess) return fail("qi21_dit_stream: cudaMalloc(resident)");
    if (s->streamed && cudaMalloc((void**) &s->d_slots, (size_t) s->slots * s->slot_bytes) != cudaSuccess)
        return fail("qi21_dit_stream: cudaMalloc(slots)");
    // each block's first tensor offset (absolute); a block's copy lands at (offset - base) in its slot
    s->block_base.assign(s->blocks.size(), 0);
    for (size_t i = 0; i < s->blocks.size(); ++i) {
        size_t base = SIZE_MAX;
        for (const auto& it : s->blocks[i]) base = std::min(base, it.off);
        s->block_base[i] = base == SIZE_MAX ? 0 : base;
    }
    std::string e;
    for (const auto& it : s->resident) {
        if (!e.empty()) break;
        e = upload(s, s->d_res + it.off, static_cast<const uint8_t*>(it.src), it.bytes);
    }
    if (s->streamed && s->res_blocks > 0)
        for (int i = 0; i < s->res_blocks && e.empty(); ++i) {
            uint8_t* dst = s->d_res + s->res_bytes + (size_t) i * s->slot_bytes;
            for (const auto& it : s->blocks[(size_t) i]) {
                if (!e.empty()) break;
                e = upload(s, dst + (it.off - s->block_base[(size_t) i]), static_cast<const uint8_t*>(it.src), it.bytes);
            }
        }
    if (!s->streamed)
        for (int i = 0; i < (int) s->blocks.size() && e.empty(); ++i) {
            uint8_t* dst = s->d_res + s->res_bytes + (size_t) i * s->slot_bytes;   // compact, block-local offsets
            for (const auto& it : s->blocks[(size_t) i]) {
                if (!e.empty()) break;
                e = upload(s, dst + (it.off - s->block_base[(size_t) i]), static_cast<const uint8_t*>(it.src), it.bytes);
            }
        }
    if (e.empty() && cudaStreamSynchronize(s->copy) != cudaSuccess) e = "qi21_dit_stream: upload failed";
    if (!e.empty()) return fail(e);
    return s;
}

bool dit_streamer_streamed(const DitStreamer* s) { return s && s->streamed; }
size_t dit_streamer_slots(const DitStreamer* s) { return s ? (size_t) s->slots : 0; }
size_t dit_streamer_slot_bytes_total(const DitStreamer* s) {
    return s && s->streamed ? (size_t) s->slots * s->slot_bytes : 0;
}
uint8_t* dit_streamer_resident(DitStreamer* s) { return s ? s->d_res : nullptr; }
size_t dit_streamer_block_base(const DitStreamer* s, int block) {
    return s && block >= 0 && block < (int) s->block_base.size() ? s->block_base[(size_t) block] : 0;
}

uint8_t* dit_streamer_block(DitStreamer* s, int block) {
    if (!s || block < 0 || block >= (int) s->blocks.size()) return nullptr;
    if (!s->streamed || block < s->res_blocks) return s->d_res + s->res_bytes + (size_t) block * s->slot_bytes;
    return s->d_slots + (size_t) (block % s->slots) * s->slot_bytes;
}

void dit_streamer_issue(DitStreamer* s, int block) {
    if (!s || !s->streamed || block < 0 || block >= (int) s->blocks.size() || block < s->res_blocks) return;
    const int slot = block % s->slots;
    cudaStreamWaitEvent(s->copy, s->done_ev[slot], 0);
    uint8_t* dst = s->d_slots + (size_t) slot * s->slot_bytes;
    for (const auto& it : s->blocks[(size_t) block]) {
        const std::string e = upload(s, dst + (it.off - s->block_base[(size_t) block]),
                                     static_cast<const uint8_t*>(it.src), it.bytes);
        if (!e.empty()) {
            std::fprintf(stderr, "%s\n", e.c_str());
            continue;                              // the compute stream then hits the broken slot
        }
        ++s->blocks_copied;
        s->bytes_copied += it.bytes;
    }
    cudaEventRecord(s->up_ev[slot], s->copy);
}

void dit_streamer_wait(DitStreamer* s, int block) {
    if (!s || !s->streamed || block < 0 || block >= (int) s->blocks.size() || block < s->res_blocks) return;
    cudaStreamWaitEvent(s->compute, s->up_ev[block % s->slots], 0);
}

void dit_streamer_done(DitStreamer* s, int block) {
    if (!s || !s->streamed || block < 0 || block >= (int) s->blocks.size() || block < s->res_blocks) return;
    cudaEventRecord(s->done_ev[block % s->slots], s->compute);
}

size_t dit_streamer_blocks_copied(const DitStreamer* s) { return s ? s->blocks_copied : 0; }
size_t dit_streamer_bytes_copied(const DitStreamer* s) { return s ? s->bytes_copied : 0; }

void dit_streamer_close(DitStreamer* s) {
    if (!s) return;
    if (s->d_slots) cudaFree(s->d_slots);
    if (s->d_res) cudaFree(s->d_res);
    for (int b = 0; b < 2; ++b) {
        if (s->pinned[b]) cudaFreeHost(s->pinned[b]);
        if (s->pin_ev[b]) cudaEventDestroy(s->pin_ev[b]);
    }
    for (int b = 0; b < 8; ++b) {
        if (s->up_ev[b]) cudaEventDestroy(s->up_ev[b]);
        if (s->done_ev[b]) cudaEventDestroy(s->done_ev[b]);
    }
    if (s->streamed && s->copy) cudaStreamDestroy(s->copy);
    delete s;
}

}  // namespace strata::image
