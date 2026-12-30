#include "encoder.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>

namespace strata::minicpmo {
namespace {

void require(bool ok, const std::string& name) {
    if (!ok) throw std::invalid_argument("MiniCPM-o media: " + name);
}

class Weights {
    GgufModel file;
    Memory* memory;
    sycl::queue* q;
    bool image;
    int d, f;

    template <class T>
    void upload(const std::string& name, const std::vector<uint64_t>& shape, T* target) {
        size_t shard;
        const auto* t = file.find(name, &shard);
        require(t && t->shape == shape && t->type == (sizeof(T) == 2 ? 1u : 0u) && file.in_bounds(*t, shard),
                "wrong or missing weight " + name);
        if (q) q->memcpy(target, file.shard(shard).tensor_data(*t), tensor_payload_bytes(*t));
    }
public:
    Weights(sycl::queue* queue, Tower& t, const std::string& path)
        : file(GgufModel::open(path)), memory(t.mem.get()), q(queue), image(t.image), d(t.width), f(t.intermediate) {
        auto check = [&](std::string name, int expected) {
            const auto* m = file.meta().get(name);
            require(m && m->num() == expected, "mismatched " + name);
        };
        const auto* arch = file.meta().get("general.architecture");
        require(arch && arch->s == (image ? "clip" : "whisper"), "unexpected encoder architecture");
        if (image) {
            const auto* tag = file.meta().get("clip.projector_type");
            require(tag && tag->s == "minicpmo5", "expected the MiniCPM-o 5.5 vision GGUF");
            check("clip.vision.block_count", 27);
            check("clip.vision.embedding_length", d);
            check("clip.vision.attention.head_count", 16);
            check("clip.vision.patch_size", 14);
            check("clip.vision.projector.scale_factor", 4);
            const auto* m = file.meta().get("clip.vision.wa_layer_indexes");
            require(m && m->items.size() == 1 && m->items[0].u == 6, "unexpected vision merge layer");
        } else {
            check("encoder_layers", 24);
            check("d_model", d);
            check("encoder_attention_heads", 16);
            check("audio_pool_step", 5);
            check("n_mel", 80);
            check("n_fft", 201);
            const auto* filters = file.meta().get("filters");
            require(filters && filters->type == MetaType::ARRAY && filters->elem == MetaType::F32 &&
                    filters->count == 80 * 201, "expected 80 by 201 mel filters");
        }
    }
    ~Weights() { if (q) q->wait(); }
    template <class T> T* tensor(const std::string& name, std::vector<uint64_t> shape) {
        size_t count = 1;
        for (auto v : shape) count *= v;
        auto* p = memory ? memory->alloc<T>(count) : nullptr;
        upload(name, shape, p);
        return p;
    }
    Norm norm(const std::string& name, int size) {
        const std::vector<uint64_t> shape{uint64_t(size)};
        return {size, tensor<float>(name + ".weight", shape), tensor<float>(name + ".bias", shape),
                image ? 1.e-6f : 1.e-5f};
    }
    Linear projection(const std::string& name, int in, int out) {
        return {in, out, tensor<Half>(name + ".weight", {uint64_t(in), uint64_t(out)}),
                tensor<float>(name + ".bias", {uint64_t(out)})};
    }
    Linear convolution(const std::string& name, int in) {
        return {3 * in, d, tensor<Half>(name + ".weight", {3, uint64_t(in), uint64_t(d)}),
                tensor<float>(name + ".bias", {1, uint64_t(d)})};
    }
    Linear qkv(const std::string& name) {
        auto* w = memory ? memory->alloc<Half>(size_t(3) * d * d) : nullptr;
        auto* b = memory ? memory->alloc<float>(3 * d) : nullptr;
        constexpr const char* vis[3] = {"attn_q", "attn_k", "attn_v"};
        constexpr const char* aud[3] = {"attn.query", "attn.key", "attn.value"};
        for (int i = 0; i < 3; ++i) {
            std::string key = name + (image ? vis[i] : aud[i]);
            upload(key + ".weight", {uint64_t(d), uint64_t(d)}, w ? w + size_t(i) * d * d : nullptr);
            if (image || i != 1) upload(key + ".bias", {uint64_t(d)}, b ? b + i * d : nullptr);
            else if (q) q->memset(b + i * d, 0, d * sizeof(float));
        }
        return {d, 3 * d, w, b};
    }
    Block layer(const std::string& name, bool merge = false) {
        const int multiple = merge ? 4 : 1;
        return {norm(name + (image ? "ln1" : "attn_ln"), d),
                norm(name + (merge ? "ds_ln" : image ? "ln2" : "mlp_ln"), d * multiple),
                qkv(name), projection(name + (image ? "attn_out" : "attn.out"), d, d),
                projection(name + (merge ? "ds_ffn_up" : image ? "ffn_down" : "mlp.0"), d * multiple, f * multiple),
                projection(name + (merge ? "ds_ffn_down" : image ? "ffn_up" : "mlp.2"), f * multiple, d)};
    }
};

void read_bytes(std::istream& file, void* dest, size_t n) {
    if (!file.read(static_cast<char*>(dest), std::streamsize(n)))
        throw std::invalid_argument("MiniCPM-o media: truncated input");
}
} // namespace

Tower::Tower(sycl::queue* q, const std::string& path, bool vision)
    : mem(q ? std::make_unique<Memory>(*q) : nullptr), image(vision), width(image ? 1152 : 1024),
      intermediate(image ? 4304 : 4096) {
    Weights w(q, *this, path);
    const uint64_t d = width;
    if (image) {
        stem = {14 * 14 * 3, width, w.tensor<Half>("v.patch_embd.weight", {14, 14, 3, d}),
                w.tensor<float>("v.patch_embd.bias", {d})};
        patch_pos = w.tensor<Half>("v.position_embd.weight", {d, 4900});
        for (int i = 0; i < 27; ++i) layers.push_back(w.layer("v.blk." + std::to_string(i) + "."));
        merger = w.layer("v.vit_merger.", true);
        final = w.norm("v.post_ln", width);
        project_norm = w.norm("mm.input_norm", 4 * width);
        project = w.projection("mm.up", 4 * width, 4 * width);
        project_out = w.projection("mm.down", 4 * width, Width);
    } else {
        stem = w.convolution("encoder.conv1", 80);
        conv = w.convolution("encoder.conv2", width);
        audio_pos = w.tensor<float>("encoder.positional_embedding", {d, 1500});
        for (int i = 0; i < 24; ++i) layers.push_back(w.layer("encoder.blocks." + std::to_string(i) + "."));
        final = w.norm("encoder.ln_post", width);
        project = w.projection("audio_projector.linear1", width, Width);
        project_out = w.projection("audio_projector.linear2", Width, Width);
    }
    if (q) q->wait_and_throw();
}

struct Encoders::Impl {
    sycl::queue& q;
    std::unique_ptr<Tower> image, audio;
    explicit Impl(sycl::queue& queue) : q(queue) {}
};

void Encoders::check(const std::string& vision, const std::string& audio) {
    if (!vision.empty()) Tower(nullptr, vision, true);
    if (!audio.empty()) Tower(nullptr, audio, false);
}

Encoders::Encoders(sycl::queue& q, const std::string& vision, const std::string& audio)
    : impl(std::make_unique<Impl>(q)) {
    if (!vision.empty()) impl->image = std::make_unique<Tower>(&q, vision, true);
    if (!audio.empty()) impl->audio = std::make_unique<Tower>(&q, audio, false);
}
Encoders::~Encoders() = default;

// MCO1 is written by terminal/tools/minicpmo_media.py. Validate the framing,
// token spans and matrix bounds before using any dimensions on the device.
Media Encoders::encode(const std::string& path, const std::vector<int32_t>& ids, Memory& request) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot open media file");
    static_assert(sizeof(Position) == 12);
    int32_t header[3];
    read_bytes(input, header, sizeof(header));
    require(header[0] == 0x314f434d && header[1] == int(ids.size()) && header[2] > 0 && header[2] <= 40,
            "bad MCO1 header");
    Media batch;
    batch.positions.resize(ids.size() + 1);
    read_bytes(input, batch.positions.data(), batch.positions.size() * sizeof(Position));
    for (auto p : batch.positions)
        require(std::min({p.t, p.y, p.x}) >= 0 && std::max({p.t, p.y, p.x}) <= MaxContext, "invalid canvas");
    int previous = 0;
    for (int i = 0; i < header[2]; ++i) {
        int32_t desc[4];
        read_bytes(input, desc, sizeof(desc));
        const auto [kind, first, h, w] = desc;
        require(kind >= 1 && kind <= 3 && first > previous && first < int(ids.size()), "invalid span");
        const bool audio = kind == 3;
        batch.has_audio |= audio;
        auto* tower = audio ? impl->audio.get() : impl->image.get();
        require(tower != nullptr, "missing encoder");
        if (audio)
            require(h >= 9 && h <= 3000 && w == 80, "invalid mel dimensions");
        else
            require(h > 0 && w > 0 && h % 4 == 0 && w % 4 == 0 && int64_t(h) * w <= 2048, "invalid patch grid");
        const int n = audio ? ((h + 1) / 2) / 5 : (h * w / 16);
        const int start = audio ? 248070 : kind == 1 ? 248078 : 248088;
        require(first + n < int(ids.size()) && ids[first - 1] == start && ids[first + n] == start + 1 &&
                std::all_of(ids.begin() + first, ids.begin() + first + n, [](int id) { return id == 248077; }),
                "media rows disagree with token IDs");
        previous = first + n;
        std::vector<float> data(size_t(h) * w * (audio ? 1 : 588));
        read_bytes(input, data.data(), data.size() * sizeof(float));
        for (float f : data) require(std::isfinite(f), "non-finite encoder input");
        auto* y = request.alloc<float>(size_t(n) * Width);
        tower->encode(impl->q, data.data(), h, w, y);
        batch.embeddings.push_back({first, n, y});
    }
    require(input.peek() == std::char_traits<char>::eof(), "unexpected trailing bytes");
    return batch;
}

} // namespace strata::minicpmo
