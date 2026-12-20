#include "lane_head.hpp"
// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

struct Bridge::Impl {
#ifdef STRATA_SPLIT_LANE_HEAD
    std::vector<int32_t> head_vocab;
#endif
    int device = -1;
    bool dual=false;
    uint8_t* peer_ref=nullptr;
    float* tap_scratch=nullptr;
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
    for(auto i=p_->d.size();i-->0;){
        auto& dr=p_->d[i]; if(dr->device()>=0)cudaSetDevice(dr->device());
        dr.reset();
        if(i<p_->stage.size()&&p_->stage[i])cudaFree(p_->stage[i]);
        if(i==1 && p_->dual){if(p_->tap_scratch)cudaFree(p_->tap_scratch);if(p_->peer_ref)cudaFree(p_->peer_ref);}
    }
    if(p_->device>=0)cudaSetDevice(p_->device);
    if (p_->head) cudaFree(p_->head);
}

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                  std::function<void(int, float*)> embed, std::string& err) {
    Impl& I = *p_;
    I.device = device;
    I.embed = std::move(embed);
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
#ifdef _WIN32
    if (!std::getenv("STRATA_DF2_RING_LOG")) _putenv_s("STRATA_DF2_RING_LOG", "0");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 0);
#endif
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    I.d.emplace_back(new Dflash2Drafter);
    Dflash2Drafter& parent = *I.d[0];
    if (!parent.load(pack, device, err)) return false;
#ifdef STRATA_SPLIT_LANE_HEAD
    const bool dual = lane_head::flag("FNX_DF2_DUAL");
    const bool shared = dual || lane_head::flag("FNX_DF2_SHARED_HEAD");
    const char* skip = std::getenv("STRATA_DF2_SKIP");
    if (shared && skip && std::strstr(skip, "head")) {
        err = "dflash2: remove 'head' from STRATA_DF2_SKIP before using shared or dual heads";
        return false;
    }
#else
    const bool dual = false;
#endif
    if(dual && (lanes!=2 || device!=0)) {
        err="split requires two lanes on the host path";return false;
    }
    int count=0;
    if (dual && (cudaGetDeviceCount(&count)!=cudaSuccess || count!=2)) {err="split requires two visible cards";return false;}
    I.dual = dual;
    for(int i=1;i<lanes;i++){
        I.d.emplace_back(new Dflash2Drafter);
        if (dual) {
            if(!I.d.back()->load(pack,1,err))return false;
            if(I.d.back()->tap_layers()!=parent.tap_layers()){err="inconsistent taps";return false;}
        } else if(!I.d.back()->clone_alloc(parent,err))return false;
    }
    if(cudaSetDevice(device)!=cudaSuccess){err="split home";return false;}
    const size_t bytes = vocab.size() * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
    I.extra += bytes;
#ifdef STRATA_SPLIT_LANE_HEAD
    if (shared && lanes <= 2 && head_type == 8 && parent.n_embd() == kNEmbd && row_bytes == kNEmbd/32 * 34)
        I.head_vocab = vocab;
#endif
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
        if(cudaSetDevice(I.d[i]->device())!=cudaSuccess){err="split stage device";return false;}
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.extra += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        I.stage.push_back(s);
        if(cudaMemcpy(s,rows.data(),rows.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess){err="split stage copy";return false;}
        I.anchor.emplace_back((size_t) N, 0.f);
    }
    if (!parent.bind_raw(fn, I.head, head_type, (int64_t) vocab.size(), vocab, err)) return false;
    for(int i=1;i<lanes;++i){
        auto& dr=*I.d[i];
        if (dual) {
            if(cudaSetDevice(dr.device())!=cudaSuccess || cudaMalloc((void**)&I.peer_ref,bytes)!=cudaSuccess ||
               cudaMemcpy(I.peer_ref,head_rows,bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {err="split peer reference";return false;}
            I.extra += bytes;
            if(!dr.bind_raw(fn,I.peer_ref,head_type,(int64_t)vocab.size(),vocab,err))return false;
        } else if(!dr.clone_bind(parent,err))return false;
    }
    if(cudaSetDevice(device)!=cudaSuccess){err="split home restore";return false;}
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
    I.taps = parent.tap_layers();
    return true;
}

#ifdef STRATA_SPLIT_LANE_HEAD
bool Bridge::try_shared_head(const std::vector<HeadShard>& shards) {
    auto& I = *p_;
    if (shards.size()!=2 || shards[0].device!=I.device || I.head_vocab.empty() || !I.head) return false;
    if (I.dual && (shards[1].device!=I.d[1]->device() || !I.peer_ref)) return false;
    struct Reset {int device; ~Reset(){cudaSetDevice(device);}} reset{I.device};
    std::vector<HeadFn> ops; size_t resident=0;
    try {
        for(size_t i=0;i<I.d.size();++i){
            auto& d=*I.d[i];
            if(cudaSetDevice(d.device())!=cudaSuccess)throw std::runtime_error("split head device");
            size_t local=0;
            auto fn=make_head(shards,I.head_vocab,(I.dual&&i==1)?I.peer_ref:I.head,d.stream(),local);
            if(!fn)return false;
            resident+=local;
            ops.push_back(std::move(fn));
        }
    }catch(const std::bad_alloc&){return false;}
    for(size_t i=0;i<I.d.size();++i)I.d[i]->use_peer_head(std::move(ops[i]));
    I.extra += resident;
    const size_t ref_bytes = I.head_vocab.size() * (kNEmbd/32*34);
    if(I.peer_ref){
        if(cudaSetDevice(I.d[1]->device())!=cudaSuccess || cudaFree(I.peer_ref)!=cudaSuccess) throw std::runtime_error("split peer reference release");
        I.peer_ref=nullptr;
        I.extra -= ref_bytes;
    }
    if(cudaSetDevice(I.device)!=cudaSuccess||cudaFree(I.head)!=cudaSuccess)throw std::runtime_error("split home reference release");
    I.head=nullptr;
    I.extra -= ref_bytes;
    std::fprintf(stderr,"split installed %zu private projections, homes %d %d, packs=%d, packed heads released\n",I.d.size(),I.device,I.d.back()->device(),1+int(I.dual));
    return true;
}
#endif

int Bridge::device() const { return p_->device; }
int Bridge::owner(int lane) const {return p_->d.at(lane)->device();}
float* Bridge::second_taps() const {return p_->tap_scratch;}
void Bridge::alloc_taps(size_t elements) {
    if(!p_->dual)return;
    if(cudaSetDevice(owner(1))!=cudaSuccess||cudaMalloc(&p_->tap_scratch,elements*sizeof(float))!=cudaSuccess) throw std::runtime_error("split tap allocation");
    p_->extra += elements * sizeof(float);
    if(cudaSetDevice(owner(0))!=cudaSuccess)throw std::runtime_error("split restore");
}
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
    if(cudaSetDevice(owner(lane))!=cudaSuccess){err="split context owner";return false;}
    return p_->d[(size_t) lane]->context(taps_dev, n, pos0, err);
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    if(cudaSetDevice(I.d.at(lane)->device())!=cudaSuccess){err="split launch device";return false;}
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
void Bridge::reset(int lane) {int old; if(cudaGetDevice(&old)!=cudaSuccess||cudaSetDevice(owner(lane))!=cudaSuccess)throw std::runtime_error("split reset");p_->d.at(lane)->reset();cudaSetDevice(old);}
int64_t Bridge::ring_hi(int lane) const { return p_->d[(size_t) lane]->ring_hi(); }
void Bridge::set_max_drafts(int n) { for (auto& d : p_->d) d->set_max_drafts(n); }
double Bridge::ms_gpu(int lane) const { return p_->d[(size_t) lane]->ms_gpu; }
long Bridge::rounds(int lane) const { return (long) p_->d[(size_t) lane]->rounds; }

bool Bridge::prepare(std::string& err) {
    for (auto& d : p_->d) {
        if(cudaSetDevice(d->device())!=cudaSuccess || !d->prepare(d->landing(), err))return false;
    }
    if(cudaSetDevice(device())!=cudaSuccess)return false;
    return true;
}

}  // namespace df2
}  // namespace fnx
