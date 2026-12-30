#pragma once

#include "media.hpp"
#include "draft.hpp"
#include <cstdio>
#include <memory>

namespace strata::minicpmo {
constexpr int AttnRows = 256, KeyTile = 64, PanelRows = 64;
// Let a large group of expert rows share the same weights without changing
// the projection shapes and GDN state boundaries of a 1,024-row prompt.
constexpr int DenseRows = 1024;
constexpr size_t PlanBytes = 128 * 1024;

struct State {
    int pos = 0, base = 0;
    bool packed = false;
    uint8_t* mixer = nullptr;
    Half *keys = nullptr, *values = nullptr;
};

struct PromptAttention;
struct Workspace {
#ifdef STRATA_MINICPMO_SDPA
    std::shared_ptr<PromptAttention> prompt;
#endif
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

#ifdef STRATA_MINICPMO_SDPA
void prompt_attention(sycl::queue& q, Workspace& w, State& s, int rows, int begin, int capacity);
#endif

// Long-context decode consumes transposed blocks of 16 keys.
constexpr int LongKeys = 8192;
inline constexpr int cache_pitch(int ctx) {
    return (ctx + 127) & ~127;
}
void prepare_keys(sycl::queue& q, State& state, int length, int pitch);
void decode_heads(sycl::queue& q, const float* query, const float* norm, const Half* k, const Half* v, float* out,
                  float* tmp, int rows, int begin, int capacity, bool packed);
// Prompts produce a packed FP16 projection input in w.input. Short
// steps write w.mix for Q8_1 quantization. KV addresses use absolute positions. Only rotary embeddings
// use the media-aware (time, height, width) canvas.
void attention(sycl::queue& q, Workspace& w, const Layer& l, State& s, int rows, int begin, int capacity);

void router_inputs(sycl::queue&, const float*, const float*, float*, Half*, int);
void route_window(sycl::queue&, Workspace&, const uint8_t* cache, size_t stride, int rows);
void expert_rows(sycl::queue& q, bool six, const unsigned long long* ptr, const int* starts, const int* count,
                 const int* slots, const int* tokens, const float* unpacked, uint8_t* scratch, Half* workspace,
                 float* out, int rows);
inline void project_coefficients(sycl::nd_item<1> it, const float* x, const float* weight, float* out, int row,
                                 int cols) {
    constexpr int wg = 128;
    const float* a = x + (row / cols) * Width;
    const float* b = weight + (row % cols) * Width;
    float val = 0;
#pragma unroll
    for (int j = 0; j < Width; j += wg) {
        const int i = j + int(it.get_local_linear_id());
        val = sycl::fma(a[i], b[i], val);
    }
    val = sycl::reduce_over_group(it.get_group(), val, sycl::plus<float>());
    if (it.get_local_linear_id() == 0) out[row] = val;
}
void input_rows(sycl::queue&, const Layer&, const Workspace&, int);
void dense_rows(sycl::queue&, const Matrix&, const uint8_t*, float*, int);

class Engine {
    friend class RealtimeSession;
    sycl::queue q;
    Memory memory;
    Model model;
    std::unique_ptr<Draft> draft;
    bool use_draft = false;
    // Verified, accepted rows waiting to supply features for the next draft.
    int pending = 0;
    std::unique_ptr<Encoders> encoders;
    State state[Layers]{};
    Workspace w{};
    int ctx, chunk, position = 0, next_rope = 0;

    void make_mixer();
    void mix(const Layer& layer, State& st, int rows);
    void project(const Matrix& m, int n, float* out);
    void prepare(const float* src, int n, int k);
    void project_f32(const float* a, const float* b, float* out, int n, int cols);
    void experts(const Layer& layer, int n, const float* next);
    void rms(const float* src, const float* skip, const float* weight, int n, float* out);
    void forward(const int32_t* ids, const Position* pos, int n, int output_rows, const Media* media = nullptr);
    int predict(FILE* logits);
    void select(int32_t* predictions, int rows, FILE* logits);

  public:
    Engine(const std::string& file, int context, int chunk_size);
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    void reset();
    void set_encoders(const std::string& image, const std::string& sound);
    int prefill(const std::vector<int32_t>& ids, FILE* logits, const std::string& media);
    int step(int32_t token, FILE* logits = nullptr);
    void window(const int32_t* ids, int n, int32_t* predictions);
    void rewind(int n);
    void set_draft(const std::string& path);
    void commit_pending();
    int propose(int token, int32_t* ids, int limit);
    bool drafting() const { return use_draft; }
    int context() const { return ctx; }
};

void realtime(Engine& model, const std::string& audio, const std::string& vision);
void speech_worker(const std::string& path);

} // namespace strata::minicpmo
