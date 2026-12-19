// RTX CUDA regression. Run this executable twice, with STRATA_DF2_ATTN_TC=0 and =1.
// Optional directory argument enables DF2P/graph tests (temporary pack removed on success).
#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
using strata::core::Dflash2Drafter;
using namespace strata::kernels;
constexpr int rows = kDf2Rows, hd = kDf2Hd;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

void check(cudaError_t e) {
    require(e == cudaSuccess, cudaGetErrorString(e));
}

template<class T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    explicit Device(const std::vector<T>& data) : Device(data.size()) {
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Shape { int hidden, heads, kv, inter; };
constexpr Shape qwen4{2048, 16, 2, 6144}, flash{2560, 32, 8, 7680};

std::vector<float> samples(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> v(n);
    for (float& x : v) x = (int(rng() % 2049) - 1024) / 1024.f;
    return v;
}

uint64_t digest(const void* ptr, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto* bytes = static_cast<const unsigned char*>(ptr);
    for (size_t i = 0; i < n; ++i) h = (h ^ bytes[i]) * 1099511628211ull;
    return h;
}

void attention(Shape s, int anchor, int window, int slots, bool tc, bool causal) {
    const int width = s.heads * hd;
    auto q = samples(rows * width, 42);
    auto kr = samples(s.kv * slots * hd, 53), vr = samples(kr.size(), 67);
    auto kb = samples(rows * s.kv * hd, 73), vb = samples(kb.size(), 89);
    const int epoch = 7;
    std::vector<int64_t> tags(slots, -1);
    for (int j = std::max(0, anchor - slots); j < anchor; ++j)
        tags[j % slots] = (int64_t(epoch - (j % 11 == 0)) << 32) | j;

    Device<float> dq(q), dkr(kr), dvr(vr), dkb(kb), dvb(vb);
    Device<int> dp(std::vector<int>{anchor}), de(std::vector<int>{epoch});
    Device<int64_t> dt(tags);
    Device<float> part(kDf2MaxChunks * (s.heads / 4) * 32 * 130), xd(q.size() / 32);
    Device<int8_t> xq(q.size());
    check(cudaMemset(xd.p, 0xff, q.size() / 32 * sizeof(float)));
    check(cudaMemset(xq.p, 0x80, q.size()));
    if (s.heads == flash.heads)
        df2_attention(dq.p, dkr.p, dvr.p, dkb.p, dvb.p, dp.p, slots, window, part.p, xq.p, xd.p, nullptr, dt.p, de.p, causal);
    else
        df2_attention(dq.p, dkr.p, dvr.p, dkb.p, dvb.p, dp.p, slots, window, s.heads, s.kv, part.p, xq.p, xd.p, nullptr, dt.p, de.p, causal);
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    const auto codes = xq.read(q.size());
    const auto scales = xd.read(q.size() / 32);
    int worst_code = 0;
    float worst_scale = 0;
    double sum_error = 0, sum_ref = 0;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < s.heads; ++h) {
            const size_t out = (r * s.heads + h) * hd;
            const int kh = h / (s.heads / s.kv);
            std::vector<float> scores;
            std::vector<const float*> values;
            auto add = [&](const float* k, const float* v) {
                float dot = 0;
                for (int d = 0; d < hd; ++d) dot += q[out + d] * k[d];
                scores.push_back(dot / std::sqrt(float(hd)));
                values.push_back(v);
            };
            for (int j = std::max(0, anchor + r - window + 1); j < anchor; ++j) {
                if (tags[j % slots] != ((int64_t(epoch) << 32) | j)) continue;
                const size_t from = (kh * slots + j % slots) * hd;
                add(kr.data() + from, vr.data() + from);
            }
            for (int b = 0; b < (causal ? r + 1 : rows); ++b) {
                const size_t from = (b * s.kv + kh) * hd;
                add(kb.data() + from, vb.data() + from);
            }
            const float high = *std::max_element(scores.begin(), scores.end());
            float sum = 0, value[hd]{};
            for (size_t i = 0; i < scores.size(); ++i) {
                const float prob = std::exp(scores[i] - high);
                sum += prob;
                for (int d = 0; d < hd; ++d) value[d] += prob * values[i][d];
            }
            for (float& v : value) v /= sum;
            for (int b = 0; b < hd; b += 32) {
                float amax = 0;
                for (int d = b; d < b + 32; ++d) amax = std::max(amax, std::abs(value[d]));
                const float ref_scale = amax / 127.f;
                const float scale = scales[(out + b) / 32];
                require(std::isfinite(scale) && scale > 0, "unwritten or invalid attention scale");
                worst_scale = std::max(worst_scale, std::abs(scale / ref_scale - 1));
                for (int d = b; d < b + 32; ++d) {
                    const int code = codes[out + d];
                    worst_code = std::max(worst_code, std::abs(code - int(std::nearbyint(value[d] / ref_scale))));
                    sum_error += std::pow(value[d] - scale * code, 2);
                    sum_ref += std::pow(value[d], 2);
                }
            }
        }
    }
    const double rel = std::sqrt(sum_error / sum_ref);
    const uint64_t hash = digest(codes.data(), codes.size(), digest(scales.data(), scales.size() * sizeof(float)));
    std::printf("attention %d:%d anchor=%d window=%d tc=%d causal=%d max_code=%d max_rel_scale=%.6f rel_rms=%.6f hash=%016llx\n",
                s.heads, s.kv, anchor, window, tc, causal, worst_code, worst_scale, rel, (unsigned long long)hash);
    require(worst_code <= (tc ? 3 : 1) && worst_scale < (tc ? .015f : .0001f) && rel < .012, "attention disagrees with FP32 reference");
}

// A sparse, nonzero Q8 matrix in every projection. Each output row reads a different input
// element, so a wrong width or row stride changes the residuals, logits or logged context.
void make_pack(const std::filesystem::path& path, Shape s) {
    constexpr int vocab = 1024, rank = 256;
    const int H = s.hidden, Q = s.heads * hd, K = s.kv * hd;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    constexpr uint32_t data_off = 16384;
    uint64_t offset = 0;
    std::ostringstream index;
    const char* taps = s.hidden == qwen4.hidden ? "19,23,27,31,35" : "5,15,25,35,45";
    index << "cfg hidden " << H << "\ncfg heads " << s.heads << "\ncfg kv_heads " << s.kv
          << "\ncfg inter " << s.inter << "\ncfg taps " << taps << "\ncfg layers 5\ncfg head_dim 128\ncfg window 2048\ncfg conv_group 16\n"
          << "cfg block 8\ncfg conv_kernel 2\ncfg rank 256\ncfg top_k 16\ncfg mask_token 1\ncfg vocab 1024\n";
    auto tensor = [&](const std::string& name, const char* type, int r, int c, size_t bytes) {
        offset = (offset + 255) & ~uint64_t(255);
        index << "t " << name << " " << type << " " << r << " " << c << " " << offset << " " << bytes << "\n";
        f.seekp(data_off + offset);
        offset += bytes;
    };
    auto matrix = [&](const std::string& name, int r, int c) {
        const size_t rowbytes = c / 32 * 34;
        tensor(name, "q8_0", r, c, r * rowbytes);
        const char one[2] = {0, 0x38}; // fp16 0.5
        for (int i = 0; i < r; ++i) {
            const int col = (37 * i + 7) % c;
            const auto block = data_off + offset - (r - i) * rowbytes + (col / 32) * 34;
            f.seekp(block);
            f.write(one, 2);
            f.seekp(block + 2 + col % 32);
            f.put(i % 3 ? 1 : -1);
        }
    };
    auto vec = [&](const std::string& name, int r, int c) {
        std::vector<float> w(r * c, 1.f);
        tensor(name, "f32", r, c, w.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
    };
    matrix("fc.weight", H, 5 * H);
    vec("hidden_norm.weight", H, 1);
    vec("norm.weight", H, 1);
    for (int l = 0; l < 5; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        matrix(p + "self_attn.q_proj.weight", Q, H);
        matrix(p + "self_attn.k_proj.weight", K, H);
        matrix(p + "self_attn.v_proj.weight", K, H);
        matrix(p + "self_attn.o_proj.weight", H, Q);
        matrix(p + "mlp.gate_proj.weight", s.inter, H);
        matrix(p + "mlp.up_proj.weight", s.inter, H);
        matrix(p + "mlp.down_proj.weight", H, s.inter);
        for (const char* conv : {"attention_conv.", "mlp_conv."}) {
            matrix(p + conv + "kernel_projection.weight", 4 * (H / 16), H);
            vec(p + conv + "base_kernel", 4, H);
        }
        vec(p + "input_layernorm.weight", H, 1);
        vec(p + "post_attention_layernorm.weight", H, 1);
        vec(p + "self_attn.q_norm.weight", hd, 1);
        vec(p + "self_attn.k_norm.weight", hd, 1);
    }
    matrix("candidate_selector.hidden_projection.weight", rank, H);
    for (const char* name : {"predecessor_codebook", "successor_codebook"}) {
        tensor(std::string("candidate_selector.") + name, "bf16", vocab, rank, vocab * rank * 2);
        f.seekp(data_off + offset - 1);
        f.put(0);
    }
    index << "end\n";
    std::string body = index.str();
    require(body.size() <= data_off - 12, "pack index too large");
    body.resize(data_off - 12, ' ');
    const uint32_t header[] = {1, (uint32_t)body.size()};
    f.seekp(0);
    f.write("DF2P", 4);
    f.write(reinterpret_cast<const char*>(header), sizeof(header));
    f.write(body.data(), body.size());
    f.close();
    require(bool(f), "pack write failed");
}

void graph(const std::filesystem::path& dir, Shape s) {
    const auto pack = dir / ("synthetic-df2-" + std::to_string(s.hidden) + ".pack");
    make_pack(pack, s);
    constexpr int vocab = 1024, ctx = 17;
    const size_t tap_width = 5 * s.hidden;
    Device<float> taps(samples(ctx * tap_width, 77)), embed(samples(rows * s.hidden, 89));
    const int rowbytes = s.hidden / 32 * 34;
    std::vector<uint8_t> head(vocab * rowbytes);
    for (int i = 0; i < vocab; ++i) {
        const int col = (i * 31) % s.hidden;
        const size_t at = i * rowbytes + (col / 32) * 34;
        head[at + 1] = 0x38;
        head[at + 2 + col % 32] = (uint8_t) (1 + i % 7);
    }
    Device<uint8_t> weights(head);
    Dflash2Drafter d;
    std::string err;
    require(d.load(pack.string(), 0, err), err);
    std::filesystem::remove(pack);
    require(d.bind_raw([&](const int32_t*, int n, float* out, cudaStream_t cs) {
        check(cudaMemcpyAsync(out, embed.p, n * s.hidden * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    }, weights.p, 8, vocab, {}, err), err);
    require(d.prepare(taps.p, err), err);
    require(d.ms_capture > 0 && d.n_embd() == s.hidden, "graphs not captured");
    require(d.context(taps.p, ctx, 0, err), err); // 64-row batch scratch, including the ring log
    std::vector<int32_t> tokens(ctx, 3);
    d.note_rows(tokens.data(), ctx, 0);
    int pos = ctx;
    uint64_t hash = 0;
    for (int n = 1; n <= rows; ++n) {
        int32_t draft[rows - 1];
        float prob[rows - 1];
        require(d.draft(taps.p, n, pos, 5, draft, prob, err), err);
        for (int i = 0; i < rows - 1; ++i)
            require(draft[i] >= 0 && draft[i] < vocab && prob[i] > 0 && prob[i] <= 1, "invalid selector result");
        hash = digest(draft, sizeof(draft), digest(prob, sizeof(prob), hash));
        std::vector<float> output;
        require(d.debug_rows(output, err), err);
        hash = digest(output.data(), output.size() * sizeof(float), hash);
        pos += n;
    }
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    std::vector<float> before, after;
    std::vector<int64_t> tags, tags_after;
    require(d.debug_ring(before, tags, err), err);
    const auto slot_matches = [&](const std::vector<float>& a, const std::vector<float>& b, int slot) {
        const size_t per = (size_t) Dflash2Drafter::kRing * (size_t) s.kv * hd;
        for (int l = 0; l < 5; ++l)
            for (int kv = 0; kv < 2; ++kv)
                for (int h = 0; h < s.kv; ++h) {
                    const size_t off = ((size_t) l * 2 + (size_t) kv) * per + ((size_t) h * Dflash2Drafter::kRing + (size_t) slot) * hd;
                    if (std::memcmp(&a[off], &b[off], hd * sizeof(float)) != 0) return false;
                }
        return true;
    };
    {
        int32_t d_bo[rows - 1], d_tent[rows - 1];
        float p_bo[rows - 1], p_tent[rows - 1];
        require(d.draft_block_only(pos + 7, 5, d_bo, p_bo, err), err);
        for (int i = 0; i < rows - 1; ++i)
            require(d_bo[i] >= 0 && d_bo[i] < vocab && p_bo[i] > 0 && p_bo[i] <= 1, "invalid block-only selector result");
        require(d.debug_ring(after, tags_after, err), err);
        require(before == after && tags == tags_after, "draft_block_only mutated committed KV ring");

        constexpr int n_tent = 4;
        require(d.draft_tentative(taps.p, n_tent, pos, 5, d_tent, p_tent, err), err);
        for (int i = 0; i < rows - 1; ++i)
            require(d_tent[i] >= 0 && d_tent[i] < vocab && p_tent[i] > 0 && p_tent[i] <= 1, "invalid tentative selector result");
        require(d.rollback_tentative(pos, n_tent, err), err);
        require(d.debug_ring(after, tags_after, err), err);
        for (int i = 0; i < n_tent; ++i)
            require(tags_after[(pos + i) % d.kRing] == -1, "rollback_tentative left tentative ring tag live");
        for (int j = 0; j < pos; ++j)
            require(tags_after[j % d.kRing] == tags[j % d.kRing] && slot_matches(before, after, j % d.kRing),
                    "tentative draft/rollback altered committed KV slot or tag");
    }
    require(d.context(taps.p, 1, d.kRing, err), err); // overwrite slot zero, then rebuild it from the log
    bool cold = false;
    require(d.begin_request(tokens.data(), ctx, ctx, &cold) && !cold && d.last_rebuilt == 1, "ring log rebuild failed");
    require(d.debug_ring(after, tags, err), err);
    for (int j = 0; j < ctx; ++j)
        require(slot_matches(before, after, j % d.kRing), "rebuilt KV differs from original");
    require(tags[0] == 0, "rebuilt tag[0] mismatch");
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    std::printf("graph %d:%d hidden=%d captures=8 replays=%lld rebuilt=%lld hash=%016llx cudaSuccess\n",
                s.heads, s.kv, s.hidden, (long long)d.rounds, (long long)d.last_rebuilt, (unsigned long long)hash);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const char* env = std::getenv("STRATA_DF2_ATTN_TC");
        const bool tc = !env || env[0] != '0';
        for (Shape s : {flash, qwen4}) {
            for (bool causal : {false, true}) {
                attention(s, 0, 2048, 2064, tc, causal);
                attention(s, 97, 19, 32, tc, causal);
                attention(s, 2183, 2048, 2064, tc, causal);
            }
            if (argc > 1) graph(argv[1], s);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
