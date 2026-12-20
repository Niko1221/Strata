// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"
#ifdef STRATA_SPLIT_LANE_HEAD
#include "lane_head.hpp"
#include <algorithm>
#include <stdexcept>
#endif

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

struct Bridge::Impl {
#ifdef STRATA_SPLIT_LANE_HEAD
    std::vector<float*> windows;   // one per owner, except card zero (owned by Engine)
#endif
    int device = -1;
    std::vector<std::unique_ptr<Dflash2Drafter>> d;
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the card (row 0 the anchor, the rest the mask token)
    std::vector<std::vector<float>> anchor; // per lane, host: the anchor's embedding row
    std::vector<float> mask;                // the mask token's embedding row
    std::function<void(int, float*)> embed;
    uint8_t* head = nullptr;
    uint64_t extra = 0;
    std::vector<int> taps;
    int lane_of(cudaStream_t cs) const {
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i]->stream() == cs) return (int) i;
        return -1;
    }
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    if (p_->device >= 0) cudaSetDevice(p_->device);
#ifdef STRATA_SPLIT_LANE_HEAD
    if (!p_->windows.empty()) {
        // Free the clones and their graphs before the pack and vocabulary they borrow.
        for (size_t i = p_->d.size(); i-- > 0;) {
            auto& d = p_->d[i];
            if (d->device() >= 0) cudaSetDevice(d->device());
            d.reset();
            if (i < p_->stage.size() && p_->stage[i]) cudaFree(p_->stage[i]);
            if (i < p_->windows.size() && p_->windows[i]) cudaFree(p_->windows[i]);
        }
        cudaSetDevice(p_->device);
        return;
    }
#endif
    for (auto& dr : p_->d) dr.reset();   // (their streams and buffers first)
    for (float* s : p_->stage) if (s) cudaFree(s);
    if (p_->head) cudaFree(p_->head);
}

static void disable_ring_log() {
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
#ifdef _WIN32
    if (!std::getenv("STRATA_DF2_RING_LOG")) _putenv_s("STRATA_DF2_RING_LOG", "0");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 0);
#endif
}

#ifdef STRATA_SPLIT_LANE_HEAD
int Bridge::owners() const { return p_->windows.empty() ? 1 : (int) p_->windows.size(); }
int Bridge::owner(int lane) const { return lane_head::owner(lane, owners()); }
float* Bridge::tap_window(int card, float* first) const { return card == 0 ? first : p_->windows.at(card); }

bool Bridge::distribute(const std::string& pack, int lanes, const std::vector<HeadShard>& shards,
                        const std::vector<int32_t>& vocab, const void* rows, size_t row_bytes, int max_rows,
                        std::function<void(int, float*)> embed, std::string& err) {
    const int cards = (int) shards.size();
    if (cards < 2 || cards > lane_head::max_cards || lanes < 1 || row_bytes != kNEmbd / 32 * 34) {
        err = "unsupported split geometry";
        return false;
    }
    const char* skip = std::getenv("STRATA_DF2_SKIP");
    if (skip && std::strstr(skip, "head")) throw std::runtime_error("dflash2: remove head from STRATA_DF2_SKIP");
    disable_ring_log();
    Bridge candidate;
    Impl& I = *candidate.p_;
    I.device = shards.front().device;
    I.embed = std::move(embed);
    I.windows.resize(std::min(lanes, cards));
    I.stage.resize(lanes);
    I.anchor.resize(lanes, std::vector<float>(kNEmbd));
    const size_t window_bytes = (size_t) max_rows * kTaps * kNEmbd * sizeof(float);
    std::vector<float> mask(kRows * kNEmbd);
    // Lanes [0,owners) own the packs. All other lanes borrow immutable weights
    // from the first lane on their device, but never its stream, KV or workspace.
    for (int i = 0; i < lanes; ++i) {
        const int c = candidate.owner(i), dev = shards[c].device;
        if (cudaSetDevice(dev) != cudaSuccess) throw std::runtime_error("dflash2: select owner");
        I.d.emplace_back(new Dflash2Drafter);
        auto& d = *I.d.back();
        if (i == c) {
            if (!d.load(pack, dev, err)) return false;
            if (!i) {
                I.taps = d.tap_layers();
                if (d.n_embd() != kNEmbd) { err = "unexpected embedding width"; return false; }
                I.embed(d.mask_token(), mask.data());
                for (int r = 1; r < kRows; ++r) std::copy_n(mask.data(), kNEmbd, mask.data() + r * kNEmbd);
            } else {
                if (d.n_embd() != kNEmbd || d.tap_layers() != I.taps) { err = "inconsistent packs"; return false; }
                if (cudaMalloc(&I.windows[c], window_bytes) != cudaSuccess) { err = "tap window allocation"; return false; }
                I.extra += window_bytes;
            }
        } else if (!d.clone_alloc(*I.d[c], err)) return false;
        const size_t bytes = mask.size() * sizeof(float);
        if (cudaMalloc(&I.stage[i], bytes) != cudaSuccess) { err = "embedding staging allocation"; return false; }
        I.extra += bytes;
        const cudaStream_t stream = d.stream();
        if (cudaMemcpyAsync(I.stage[i], mask.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("dflash2: embedding upload");
        if (i == c) {
            // clone_bind copies this callback. Resolve its stream only among lanes on this device.
            auto fn = [ip = &I, c, cards](const int32_t*, int n, float* out, cudaStream_t cs) {
                for (size_t k = c; k < ip->d.size(); k += cards) {
                    if (ip->d[k]->stream() != cs) continue;
                    if (cudaMemcpyAsync(out, ip->stage[k], (size_t) n * kNEmbd * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
                        throw std::runtime_error("dflash2: embedding copy");
                    return;
                }
                throw std::runtime_error("dflash2: unknown lane stream");
            };
            // No graph can be recorded until every lane has its validated projection.
            if (!d.bind_raw(fn, nullptr, 8, (int64_t) vocab.size(), vocab, err)) return false;
        } else if (!d.clone_bind(*I.d[c], err)) return false;
        d.set_max_drafts(kDrafts);
    }
    for (auto& d : I.d) {
        if (cudaSetDevice(d->device()) != cudaSuccess) throw std::runtime_error("dflash2: select head owner");
        size_t bytes = 0;
        auto head = make_head(shards, vocab, rows, d->stream(), bytes);
        if (!head) { err = "unsupported shard layout or draft head parity failure"; return false; }
        d->use_peer_head(std::move(head));
        I.extra += bytes;
    }
    if (cudaSetDevice(I.device) != cudaSuccess) throw std::runtime_error("dflash2: restore first card");
    p_.swap(candidate.p_);
    std::fprintf(stderr, "fnx: distributed DFlash2: %d lanes, %d packs, %d output shards, host staging\n", lanes, owners(), cards);
    return true;
}
#endif

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                  std::function<void(int, float*)> embed, std::string& err) {
    Impl& I = *p_;
    I.device = device;
    I.embed = std::move(embed);
    disable_ring_log();
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    I.d.emplace_back(new Dflash2Drafter);
    Dflash2Drafter& parent = *I.d[0];
    if (!parent.load(pack, device, err)) return false;
    for (int i = 1; i < lanes; ++i) {
        I.d.emplace_back(new Dflash2Drafter);
        if (!I.d.back()->clone_alloc(parent, err)) return false;
    }
    const size_t bytes = vocab.size() * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
    I.extra += bytes;
    const int N = parent.n_embd();
    I.mask.assign((size_t) N, 0.f);
    I.embed(parent.mask_token(), I.mask.data());
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    for (int i = 0; i < lanes; ++i) {
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.stage.push_back(s);
        I.extra += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        if (cudaMemcpy(s, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "split stage copy"; return false; }
        I.anchor.emplace_back((size_t) N, 0.f);
    }
    if (!parent.bind_raw(fn, I.head, head_type, (int64_t) vocab.size(), vocab, err)) return false;
    for (int i = 1; i < lanes; ++i)
        if (!I.d[(size_t) i]->clone_bind(parent, err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
    I.taps = parent.tap_layers();
    return true;
}

int Bridge::device() const { return p_->device; }
int Bridge::lanes() const { return (int) p_->d.size(); }
const std::vector<int>& Bridge::tap_layers() const { return p_->taps; }

uint64_t Bridge::vram_bytes() const {
    uint64_t v = p_->extra;
    for (const auto& d : p_->d) v += d->vram_bytes();
    return v;
}

void Bridge::tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_gr(R, 4 * kNEmbd, bo, kNEmbd, inj, 4, out + (size_t) slot * kNEmbd, out_stride, rows, kNEmbd, 4, stream);
}

float* Bridge::landing(int lane) const { return p_->d[(size_t) lane]->landing(); }
void* Bridge::stream(int lane) const { return p_->d[(size_t) lane]->stream(); }

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    return p_->d[(size_t) lane]->context(taps_dev, n, pos0, err);
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    if (cudaSetDevice(I.d.at(lane)->device()) != cudaSuccess) { err = "dflash2: select lane"; return false; }
    std::vector<float>& a = I.anchor[(size_t) lane];
    I.embed(anchor, a.data());
    // row 0 of the lane's block staging (the rest stays the mask row); ordered before the graph on the drafter's own stream
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a.data(), a.size() * 4, cudaMemcpyHostToDevice, I.d[(size_t) lane]->stream()) != cudaSuccess) {
        err = "dflash2: the anchor's embedding upload";
        return false;
    }
    Dflash2Drafter& d = *I.d[(size_t) lane];
    return d.draft_launch(d.landing(), n_new, pos0, anchor, err);
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) { return p_->d[(size_t) lane]->draft_finish(drafts, probs, err); }
void Bridge::reset(int lane) { p_->d[(size_t) lane]->reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->d[(size_t) lane]->ring_hi(); }
void Bridge::set_max_drafts(int n) { for (auto& d : p_->d) d->set_max_drafts(n); }
double Bridge::ms_gpu(int lane) const { return p_->d[(size_t) lane]->ms_gpu; }
long Bridge::rounds(int lane) const { return (long) p_->d[(size_t) lane]->rounds; }

bool Bridge::prepare(std::string& err) {
    for (auto& d : p_->d)
        if (!d->prepare(d->landing(), err)) return false;
    return true;
}

}  // namespace df2
}  // namespace fnx
