#pragma once
// hy41_load.cuh — loads all weights of Hy4.1-Flash from its GGUF files and fills hy41_weights.hpp.
//
//   gguf::Model file;  file.open({path of part 1, path of part 2});              // part 2 holds only the engram table, see engram_table()
//   hy41::Store store;                                                          // owns all memory: keep it as long as the weights are used
//   hy41::Weights w;  std::string error;
//   hy41::Placement place;  place.expert_card_bytes = 18ull << 30;              // the experts that do not fit there go to pinned host memory
//   if (!hy41::load_hy41(file, place, &store, &w, &error)) ...
//
// EXPERTS. Gate and up of an expert are one matrix here (gate rows first). Every layer has two pointer tables in device memory, [512] each. An expert lies on the
// card or in host memory that the GPU can read; gate_up and down of an expert are always at the same kind of place. Placement::order says which
// experts come first (for example the ones used most); without it the lower numbers of every layer are on the card.
// SIDE BY SIDE. ffn_routed_up and ffn_down_shexp both have 3072 rows, and their results are added. The loader puts row n of the second behind row n of the first,
// so that one product with x = [routed sum | activations of the shared expert] gives the sum.
#include "gguf_upload.cuh"
#include "hy41_weights.hpp"

#include <atomic>
#include <functional>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::hy41 {

struct Placement {
    std::size_t expert_card_bytes = std::size_t{1} << 40;  // room for experts on the card; the default takes them all
    // Optional: [layer][512] expert numbers, the ones that shall be on the card first. Layer 0 has none.
    std::vector<std::vector<int>> order;
    int threads = 12;
};

// Host memory in large pages, filled by several threads, then pinned in one piece: much faster than cudaHostAlloc (measured by Task 25g).
class HostPool {
  public:
    HostPool() = default;
    HostPool(const HostPool&) = delete;
    HostPool& operator=(const HostPool&) = delete;
    ~HostPool() { release(); }
    bool allocate(std::size_t bytes) {
        release();
        size_ = (bytes + kPage - 1) / kPage * kPage;
        if (size_ == 0) return true;
#if defined(__linux__)
        void* p = mmap(nullptr, size_ + kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        map_ = p;
        host_ = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + kPage - 1) / kPage * kPage);
        madvise(host_, size_, MADV_HUGEPAGE);
        return true;
#else
        return false;
#endif
    }
    std::uint8_t* host() const { return host_; }
    std::size_t size() const { return size_; }
    // Pins the memory. Device address of the first byte, null on an error.
    const std::uint8_t* pin(cudaError_t* e) {
        void* seen = nullptr;
        *e = cudaHostRegister(host_, size_, cudaHostRegisterMapped);
        pinned_ = *e == cudaSuccess;
        if (pinned_) *e = cudaHostGetDevicePointer(&seen, host_, 0);
        return static_cast<const std::uint8_t*>(seen);
    }
    void release() {
        if (pinned_) cudaHostUnregister(host_);
#if defined(__linux__)
        if (map_ != nullptr) munmap(map_, size_ + kPage);
#endif
        map_ = nullptr;
        host_ = nullptr;
        size_ = 0;
        pinned_ = false;
    }

  private:
    static constexpr std::size_t kPage = std::size_t{2} << 20;
    void* map_ = nullptr;
    std::uint8_t* host_ = nullptr;
    std::size_t size_ = 0;
    bool pinned_ = false;
};

struct Store {
    gguf::Uploader card;
    HostPool host;
};

namespace detail {

inline bool run_parallel(int threads, std::size_t jobs, const std::function<void(std::size_t)>& job) {
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&] { for (std::size_t i; (i = next.fetch_add(1)) < jobs;) job(i); });
    for (std::thread& t : pool) t.join();
    return true;
}

class LayerLoader {
  public:
    LayerLoader(const gguf::Model& file, gguf::Uploader* up) : file_(file), up_(*up) {}
    std::string error;

    bool fail(const std::string& why) {
        error = why;
        return false;
    }
    const gguf::Tensor* tensor(const std::string& name, std::uint64_t K, std::uint64_t N, std::uint64_t matrices, int type = -1) {
        const gguf::Tensor* t = file_.find(name);
        if (t == nullptr || t->data == nullptr) return fail("tensor " + name + " is missing"), nullptr;
        if (t->K() != K || t->N() != N || t->matrices() != matrices) return fail(name + " has an unexpected shape"), nullptr;
        if (type >= 0 && t->type_id != static_cast<std::uint32_t>(type)) return fail(name + " has another type than its kernel reads"), nullptr;
        return t;
    }
    // Rows of all tensors, one below the other.
    bool matrix(const std::string& where, const std::vector<const char*>& names, int N, int K, Matrix* out, int type = -1) {
        gguf::Tensors parts;
        for (const char* n : names) {
            const gguf::Tensor* t = tensor(where + n + ".weight", static_cast<std::uint64_t>(K), static_cast<std::uint64_t>(N) / names.size(), 1, type);
            if (t == nullptr) return false;
            parts.push_back(t);
        }
        gguf::Matrix m;
        if (!up_.matrix(parts, &m)) return fail(up_.error());
        *out = {m.data, m.type_id, m.N, m.K};
        return true;
    }
    // [left | right]: two matrices with the same number of rows, of the same type.
    bool side_by_side(const std::string& left, const std::string& right, int N, int K_left, int K_right, Matrix* out) {
        const gguf::Tensor *a = tensor(left, static_cast<std::uint64_t>(K_left), static_cast<std::uint64_t>(N), 1), *b = tensor(right, static_cast<std::uint64_t>(K_right), static_cast<std::uint64_t>(N), 1);
        if (a == nullptr || b == nullptr) return false;
        if (a->type_id != b->type_id) return fail(left + " and " + right + " have different types");
        const std::size_t ra = static_cast<std::size_t>(a->row_bytes()), rb = static_cast<std::size_t>(b->row_bytes());
        std::vector<std::uint8_t> both(static_cast<std::size_t>(N) * (ra + rb));
        for (std::size_t n = 0; n < static_cast<std::size_t>(N); ++n) {
            std::memcpy(&both[n * (ra + rb)], a->data + n * ra, ra);
            std::memcpy(&both[n * (ra + rb) + ra], b->data + n * rb, rb);
        }
        const std::uint8_t* at = nullptr;
        if (!up_.bytes(both.data(), both.size(), &at)) return fail(up_.error());
        *out = {at, a->type_id, N, K_left + K_right};
        return true;
    }
    // The bytes of a tensor as they are: values in FP32 (out: float) or BF16 (out: bytes).
    template <class T>
    bool raw(const std::string& name, std::uint64_t count, std::uint32_t type, const T** out) {
        const gguf::Tensor* t = file_.find(name);
        if (t == nullptr || t->data == nullptr) return fail("tensor " + name + " is missing");
        if (t->type_id != type || t->bytes != count * (type == kF32 ? 4 : 2)) return fail(name + " has an unexpected shape or type");
        const std::uint8_t* at = nullptr;
        if (!up_.bytes(t->data, static_cast<std::size_t>(t->bytes), &at)) return fail(up_.error());
        *out = reinterpret_cast<const T*>(at);
        return true;
    }
    bool values(const std::string& name, std::uint64_t count, const float** out) { return raw(name, count, kF32, out); }
    bool mixing(const std::string& name, int rows, Mixing* m) {
        return values(name + "_fn.weight", static_cast<std::uint64_t>(rows) * kStreams * kHidden, &m->fn) && values(name + "_base.weight", static_cast<std::uint64_t>(rows), &m->base) &&
               values(name + "_scale.weight", static_cast<std::uint64_t>(rows / 4), &m->scale);
    }

  private:
    const gguf::Model& file_;
    gguf::Uploader& up_;
};

}  // namespace detail

// The engram table: rows of 96 FP8 numbers. In its own file; null if that file was not opened.
inline const gguf::Tensor* engram_table(const gguf::Model& file) {
    const gguf::Tensor* t = file.find("per_layer_token_embd.weight");
    return t != nullptr && t->data != nullptr && t->type_id == 43 && t->K() == static_cast<std::uint64_t>(kEngramDim) ? t : nullptr;
}

inline bool load_hy41(const gguf::Model& file, const Placement& place, Store* store, Weights* w, std::string* error) {
    *w = Weights();
    gguf::Uploader* up = &store->card;
    const auto fail = [&](const std::string& why) {
        *error = why;
        return false;
    };
    std::string arch;
    int blocks = 0;
    if (!file.text("general.architecture", &arch) || arch != "hy_v4_flash" || !file.number("hy_v4_flash.block_count", &blocks)) return fail("this is not a file of Hy4.1-Flash");
    if (blocks != kBlocks && blocks != kBlocks + 1) return fail("the model has " + std::to_string(blocks) + " blocks instead of 42 and a draft head");
    const auto layer_of = [](const std::string& name) { return name.compare(0, 4, "blk.") == 0 ? std::atoi(name.c_str() + 4) : -1; };

    // Which experts go where
    const auto names = [](int l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        return std::vector<std::string>{b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"};
    };
    struct Source { const gguf::Tensor *gate, *up, *down; std::size_t up_bytes, down_bytes; };  // up_bytes: gate and up, padded
    std::vector<Source> source(static_cast<std::size_t>(kBlocks));
    const auto padded = [](std::uint64_t n) { return (static_cast<std::size_t>(n) + 255) / 256 * 256; };
    std::size_t one_of_each = 0;
    detail::LayerLoader in(file, up);
    for (int l = 1; l < kBlocks; ++l) {
        const auto n = names(l);
        Source& s = source[static_cast<std::size_t>(l)];
        s.gate = in.tensor(n[0], kLatent, kExpertDim, kExperts), s.up = in.tensor(n[1], kLatent, kExpertDim, kExperts), s.down = in.tensor(n[2], kExpertDim, kLatent, kExperts);
        if (s.gate == nullptr || s.up == nullptr || s.down == nullptr) return fail(in.error);
        if (s.gate->type_id != s.up->type_id) return fail(n[0] + " and " + n[1] + " have different types");
        s.up_bytes = padded(s.gate->matrix_bytes() + s.up->matrix_bytes()), s.down_bytes = padded(s.down->matrix_bytes());
        one_of_each += s.up_bytes + s.down_bytes;
    }
    const int per_layer = static_cast<int>(std::min<std::size_t>(kExperts, place.expert_card_bytes / one_of_each));
    w->experts_on_card = per_layer * (kBlocks - 1);

    std::size_t room = (std::size_t{64} << 20) + static_cast<std::size_t>(per_layer) * one_of_each;
    for (const gguf::Tensor& t : file.tensors()) {
        if (t.name.find("_exps.") == std::string::npos && t.name != "per_layer_token_embd.weight" && layer_of(t.name) < kBlocks) room += static_cast<std::size_t>(t.bytes) + 512;
    }
    if (!up->init(room, place.threads)) return fail(up->error());

    for (int l = 0; l < kBlocks; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        Block& y = w->block[l];
        y.sparse = is_sparse(l), y.heads = heads_of(l), y.engram = engram_slot(l);
        const int wide = y.heads * kHeadDim;
        const std::uint64_t heads = static_cast<std::uint64_t>(y.heads);
        bool good = in.mixing(b + "hc_attn", 8, &y.mix_attn) && in.mixing(b + "hc_ffn", 8, &y.mix_ffn) && in.values(b + "attn_norm.weight", kHidden, &y.attn_norm) && in.values(b + "post_attention_norm.weight", kHidden, &y.post_attn_norm) &&
                    in.values(b + "ffn_norm.weight", kHidden, &y.ffn_norm) && in.values(b + "post_ffw_norm.weight", kHidden, &y.post_ffn_norm);
        good = good && in.matrix(b, {"attn_q_a"}, kQueryDim, kHidden, &y.q_a) && in.matrix(b, {"attn_kv_a_mqa"}, kCacheRow, kHidden, &y.kv_a) && in.matrix(b, {"attn_gate"}, wide, kHidden, &y.gate) &&
               in.matrix(b, {"attn_q_b"}, wide, kQueryDim, &y.q_b) && in.matrix(b, {"attn_output"}, kHidden, wide, &y.output) && in.raw(b + "attn_k_b.weight", heads * kCacheLatent * kNope, kBF16, &y.k_b) &&
               in.raw(b + "attn_v_b.weight", heads * kHeadDim * kCacheLatent, kBF16, &y.v_b) && in.values(b + "attn_q_a_norm.weight", kQueryDim, &y.q_norm) && in.values(b + "attn_kv_a_norm.weight", kCacheLatent, &y.c_norm) &&
               in.values(b + "attn_sinks.weight", heads, &y.sinks);
        if (y.sparse) {
            good = good && in.matrix(b, {"indexer.attn_k"}, kIndexDim, kHidden, &y.index_k) && in.matrix(b, {"indexer.proj"}, kIndexHeads, kHidden, &y.index_proj) && in.matrix(b, {"indexer.attn_q_b"}, kIndexHeads * kIndexDim, kQueryDim, &y.index_q) &&
                   in.raw(b + "indexer_compressor_gate.weight", kIndexDim * kIndexDim, kBF16, &y.pool_gate) && in.raw(b + "indexer_compressor_value.weight", kIndexDim * kIndexDim, kBF16, &y.pool_value) &&
                   in.values(b + "indexer_compressor_ape.weight", 4 * kIndexDim, &y.pool_ape) && in.values(b + "indexer_compressor_norm.weight", kIndexDim, &y.pool_norm) && in.values(b + "indexer.k_norm.weight", kIndexDim, &y.index_k_norm);
        }
        if (y.engram >= 0) {
            good = good && in.matrix(b, {"engram_kv"}, kEngramProduct, kEngramRow, &y.engram_kv) && in.values(b + "engram_kv_b.weight", 5 * kHidden, &y.engram_bias) && in.values(b + "engram_gate.weight", 4 * kHidden, &y.engram_gate) &&
                   in.values(b + "engram_hc_scale.weight", 4 * kHidden, &y.engram_scale) && in.values(b + "engram_pre_gamma.weight", kHidden, &y.engram_gamma);
        }
        if (l == 0) {
            good = good && in.matrix(b, {"ffn_gate", "ffn_up"}, 2 * kDenseDim, kHidden, &y.gate_up) && in.matrix(b, {"ffn_down"}, kHidden, kDenseDim, &y.down);
        } else {
            good = good && in.matrix(b, {"ffn_gate_shexp", "ffn_up_shexp"}, 2 * kSharedDim, kHidden, &y.gate_up) && in.side_by_side(b + "ffn_routed_up.weight", b + "ffn_down_shexp.weight", kHidden, kLatent, kSharedDim, &y.merge) &&
                   in.matrix(b, {"ffn_gate_inp"}, kExperts, kHidden, &y.router, kF32) && in.values(b + "exp_probs_b.bias", kExperts, &y.router_bias) && in.matrix(b, {"ffn_routed_down"}, kLatent, kHidden, &y.routed_down);
        }
        if (!good) return fail(in.error);
    }

    // The four layers share one lookup
    std::vector<float> row_norm;
    for (int l = 0; l < kBlocks; ++l) {
        if (engram_slot(l) < 0) continue;
        const std::string n = "blk." + std::to_string(l) + ".engram_lookup_norm.weight";
        const gguf::Tensor* t = in.tensor(n, kEngramDim, kEngramHeads, 1, kF32);
        if (t == nullptr) return fail(in.error);
        const std::size_t at = row_norm.size();
        row_norm.resize(at + kEngramHeads * kEngramDim);
        std::memcpy(&row_norm[at], t->data, static_cast<std::size_t>(t->bytes));
    }
    const std::uint8_t* at = nullptr;
    if (!up->bytes(row_norm.data(), row_norm.size() * 4, &at)) return fail(up->error());
    w->engram.row_norm = reinterpret_cast<const float*>(at);
    std::vector<std::int32_t> map(kVocab);
    for (std::size_t i = 0; i < map.size(); ++i) {
        if (!file.number("hy_v4_flash.engram.token_map", &map[i], i)) return fail("the token map of the engram layers is damaged");
    }
    if (!up->bytes(map.data(), map.size() * 4, &at)) return fail(up->error());
    w->engram.token_map = reinterpret_cast<const std::int32_t*>(at);
    for (std::size_t i = 0; i < kEngramLayers * 3; ++i) if (!file.number("hy_v4_flash.ple.layer_multipliers", &w->engram.multiplier[i], i)) return fail("the multipliers of the engram layers are damaged");
    for (std::size_t i = 0; i < kEngramLayers * kEngramHeads; ++i) {
        if (!file.number("hy_v4_flash.ple.head_vocab_sizes", &w->engram.prime[i], i) || !file.number("hy_v4_flash.ple.head_offsets", &w->engram.offset[i], i)) return fail("the sizes of the engram table are damaged");
    }

    if (!in.matrix("", {"token_embd"}, kVocab, kHidden, &w->embedding, kBF16) || !in.mixing("output_hc", 4, &w->mix_out) || !in.values("output_norm.weight", kHidden, &w->out_norm) || !in.matrix("", {"output"}, kVocab, kHidden, &w->output)) return fail(in.error);

    // Experts: the card first, the rest side by side in host memory
    struct Copy { std::uint8_t* to; const gguf::Tensor *a, *b; std::uint64_t e; };
    std::vector<Copy> copies;
    std::vector<std::vector<const std::uint8_t*>> up_table(static_cast<std::size_t>(kBlocks)), down_table(static_cast<std::size_t>(kBlocks));
    if (!store->host.allocate(static_cast<std::size_t>(kExperts - per_layer) * one_of_each)) return fail("no host memory for the experts");
    std::size_t host_at = 0;
    for (int l = 1; l < kBlocks; ++l) {
        const Source& s = source[static_cast<std::size_t>(l)];
        std::vector<char> on_card(kExperts, 0);
        int left = per_layer;
        const auto choose = [&](int e) {
            if (left > 0 && e >= 0 && e < kExperts && !on_card[static_cast<std::size_t>(e)]) on_card[static_cast<std::size_t>(e)] = 1, --left;
        };
        if (static_cast<std::size_t>(l) < place.order.size()) for (int e : place.order[static_cast<std::size_t>(l)]) choose(e);
        for (int e = 0; e < kExperts; ++e) choose(e);
        auto &ups = up_table[static_cast<std::size_t>(l)], &downs = down_table[static_cast<std::size_t>(l)];
        ups.assign(kExperts, nullptr), downs.assign(kExperts, nullptr);
        for (int e = 0; e < kExperts; ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            if (on_card[i]) {
                gguf::Matrix a, d;
                if (!up->matrix({s.gate, s.up}, &a, i) || !up->matrix({s.down}, &d, i)) return fail(up->error());
                ups[i] = a.data, downs[i] = d.data;
            } else {  // for now the place in the pool, counted from 0
                copies.push_back({store->host.host() + host_at, s.gate, s.up, i});
                ups[i] = reinterpret_cast<const std::uint8_t*>(host_at + 1);
                host_at += s.up_bytes;
                copies.push_back({store->host.host() + host_at, s.down, nullptr, i});
                downs[i] = reinterpret_cast<const std::uint8_t*>(host_at + 1);
                host_at += s.down_bytes;
            }
        }
        w->block[l].experts_gate_up = {nullptr, s.gate->type_id, 2 * kExpertDim, kLatent, kExperts};
        w->block[l].experts_down = {nullptr, s.down->type_id, kLatent, kExpertDim, kExperts};
        // Marks which entries are places in the pool
        for (std::size_t i = 0; i < ups.size(); ++i) {
            if (on_card[i]) continue;
            ups[i] = reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(ups[i]) | std::uintptr_t{1} << 62);
            downs[i] = reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(downs[i]) | std::uintptr_t{1} << 62);
        }
    }
    detail::run_parallel(place.threads, copies.size(), [&](std::size_t i) {
        const Copy& c = copies[i];
        const std::size_t n = static_cast<std::size_t>(c.a->matrix_bytes());
        std::memcpy(c.to, c.a->matrix(c.e), n);
        if (c.b != nullptr) std::memcpy(c.to + n, c.b->matrix(c.e), static_cast<std::size_t>(c.b->matrix_bytes()));
    });
    const std::uint8_t* pool = nullptr;
    if (host_at > 0) {
        cudaError_t e = cudaSuccess;
        pool = store->host.pin(&e);
        if (e != cudaSuccess) return fail(std::string("pinning the experts in host memory: ") + cudaGetErrorString(e));
    }
    const auto resolve = [&](std::vector<const std::uint8_t*>& t) {
        for (const std::uint8_t*& p : t) {
            const std::uintptr_t v = reinterpret_cast<std::uintptr_t>(p);
            if ((v >> 62 & 1) != 0) p = pool + ((v & ~(std::uintptr_t{1} << 62)) - 1);
        }
    };
    for (int l = 1; l < kBlocks; ++l) {
        for (auto* t : {&up_table[static_cast<std::size_t>(l)], &down_table[static_cast<std::size_t>(l)]}) {
            resolve(*t);
            if (!up->bytes(t->data(), t->size() * sizeof(t->front()), &at)) return fail(up->error());
            (t == &up_table[static_cast<std::size_t>(l)] ? w->block[l].experts_gate_up : w->block[l].experts_down).ptr = reinterpret_cast<const std::uint8_t* const*>(at);
        }
    }
    if (!up->finish()) return fail(up->error());
    w->bytes = up->used();
    w->host_bytes = host_at;
    return true;
}

}  // namespace strata::hy41
