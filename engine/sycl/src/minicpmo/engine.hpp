#pragma once

#include "media.hpp"
#include <cstdio>

namespace strata::minicpmo {
constexpr int AttnRows = 256, KeyTile = 128, PanelRows = 64;
// Let a large group of expert rows share the same weights without changing
// the projection shapes and GDN state boundaries of a 1,024-row prompt.
constexpr int DenseRows = 1024;
constexpr size_t PlanBytes = 128 * 1024;

struct State {
    int pos = 0, base = 0;
    uint8_t* mixer = nullptr;
    Half *keys = nullptr, *values = nullptr;
};

struct Workspace {
    int32_t *tokens, *indices, *slots, *entry, *starts, *groups;
    unsigned long long* blobs;
    float *x, *h, *temp, *qkv, *z, *keys, *values, *mix, *ab;
    float *scores, *weights, *parts, *gate, *up, *shared;
    float *logits, *partial;
    Half *input, *sorted, *hidden;
    uint8_t *activation, *scratch, *gdwork, *plan;
    int64_t* count;
    int32_t* next;
    int32_t* maxima;
    Position* positions;
    size_t gdbytes;
};

// KV cache addresses use absolute prompt positions. Only rotary embeddings
// use the media-aware (time, height, width) canvas.
void attention(sycl::queue& q, Workspace& w, const Layer& l, State& s, int rows, int begin, int capacity);

class Engine {
    sycl::queue q;
    Memory memory;
    Model model;
    std::unique_ptr<Encoders> encoders;
    State state[Layers]{};
    Workspace w{};
    int ctx, chunk, position = 0, next_rope = 0;

    void make_mixer();
    void mix(const Layer& layer, State& st, int rows);
    void project(const Matrix& m, int n, float* out);
    void prepare(const float* src, int n, int k);
    void project_f32(const float* a, const float* b, float* out, int n, int cols);
    void experts(const Layer& layer, int n);
    void rms(const float* src, const float* skip, const float* weight, int n, float* out);
    void forward(const int32_t* ids, const Position* pos, int n, bool last, const Media* media = nullptr);
    int predict(FILE* logits);
public:
    Engine(const std::string& file, int context, int chunk_size);
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    void reset();
    void set_encoders(const std::string& image, const std::string& sound);
    int prefill(const std::vector<int32_t>& ids, FILE* logits, const std::string& media,
                const std::string& dump_media);
    int step(int32_t token, FILE* logits = nullptr);
    int context() const { return ctx; }
};

} // namespace strata::minicpmo
