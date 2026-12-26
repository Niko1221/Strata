// engine/src/inkling2/ink_fv51_source.cpp - Native FV51 (Neutrino-2) model source for strata-inkling
//
// Clean-room implementation of the FV51 server wire format (FERMV510 / fermion_v51_wire_v1)
// for Strata. Decodes the packed tensors to the canonical Inkling-2 trunk the engine's
// backends already consume, and re-encodes each routed expert into the native S_K expert
// body layout (see ink_gguf_transcode.h) so read_or_transcode_expert and every backend
// (CUDA / HIP / SYCL / Metal / CPU) work unchanged.
//
// Expert decode pipeline (verified against the reference decoders, family by family):
//   side/native  : raw f32/bf16 per descriptor {mode, dtype, shape}
//   side/q8_g64  : w = (u8 - 127) * fp16_scale, contiguous 64-element groups, q bytes then scales
//   attention    : v51_nf - 4-bit NF4 centroids (low nibble first), fp16 scales per 128 columns
//   experts      : hyb_l16_tb trellis (16-bit states, 144 symbols/tile, 576 columns/tile),
//                  per-row fp16 alpha, then W_canon = W_rot @ M^T with M from the rotations
//                  sidecar; encoded to S_K at the selected code (STRATA_INK_FV51_SK_CODE).
//   vocab        : read from the vocab sidecar (embed_w / head_w bf16); the tiered payload in
//                  the weights file is not decoded here.
//
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_fv51_source.h"

#include "ink_fv51_codec.h"
#include "ink_fv51_directory.h"
#include "ink_fv51_host.h"
#include "ink_host_avx2.h"
#include "ink_gguf_transcode.h"
#include "ink_manifest.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink2 {

namespace {

// NF4 centroid table used by the FV51 attention "v51_nf" quantizer (16 symmetric levels,
// no zero). Public quantization constant of the format.
constexpr float kNf4[16] = {
    -2.7325894832611084f, -2.069017171859741f, -1.6180464029312134f, -1.2562311887741089f,
    -0.9423404932022095f, -0.6567590832710266f, -0.38804829120635986f, -0.12839500606060028f,
    0.12839500606060028f, 0.38804829120635986f, 0.6567590832710266f, 0.9423404932022095f,
    1.2562311887741089f, 1.6180464029312134f, 2.069017171859741f, 2.7325894832611084f,
};

// 32-level normal-quantization table used by the 5-bit attention projections (the deeper
// layers' k/v). Public quantization constant of the format.
constexpr float kNf5[32] = {
    -3.261758327484131f, -2.6922829151153564f, -2.318986654281616f, -2.030024528503418f,
    -1.7885485887527466f, -1.5775353908538818f, -1.3876136541366577f, -1.2130192518234253f,
    -1.049916386604309f, -0.8955947756767273f, -0.7480425238609314f, -0.6057003140449524f,
    -0.4673115015029907f, -0.33182400465011597f, -0.19832269847393036f, -0.06598050147294998f,
    0.06598050147294998f, 0.19832269847393036f, 0.33182400465011597f, 0.4673115015029907f,
    0.6057003140449524f, 0.7480425238609314f, 0.8955947756767273f, 1.049916386604309f,
    1.2130192518234253f, 1.3876136541366577f, 1.5775353908538818f, 1.7885485887527466f,
    2.030024528503418f, 2.318986654281616f, 2.6922829151153564f, 3.261758327484131f,
};

constexpr int kHidden = 2304;
constexpr int kInter = 1152;
constexpr int kNPhys = 24;
constexpr int kNExperts = 128;
constexpr int kVocabUnpadded = 200058;
constexpr int kVocabPadded = 201024;
constexpr int kCoreStart = 6;
constexpr int kCoreEnd = 18;
constexpr size_t kExpertCacheHeader = 40;

std::filesystem::path expert_cache_path(const std::string& weights, int layer, uint8_t code) {
    return std::filesystem::path(weights).parent_path() / "fv51-expert-cache" /
        ("L" + std::to_string(layer) + "-sk" + std::to_string(int(code)) + ".bin");
}

bool valid_expert_cache(const uint8_t* hdr, uint64_t size, int layer, uint8_t code,
                        uint32_t body_bytes, uint64_t weights_size) noexcept {
    if (size != kExpertCacheHeader + uint64_t{kNExperts} * body_bytes ||
        std::memcmp(hdr, "STRATAFV51XC", 12) != 0 || hdr[12] != 2) return false;
    uint32_t cached_layer, cached_code, cached_bytes;
    uint64_t cached_weights;
    std::memcpy(&cached_layer, hdr + 16, 4);
    std::memcpy(&cached_code, hdr + 20, 4);
    std::memcpy(&cached_bytes, hdr + 24, 4);
    std::memcpy(&cached_weights, hdr + 32, 8);
    return cached_layer == static_cast<uint32_t>(layer) && cached_code == code &&
        cached_bytes == body_bytes && cached_weights == weights_size;
}

// Six fixed-shape BF16 projections for each physical layer.
constexpr size_t kAttentionCacheBytes = size_t{kNPhys} * kHidden *
    (3072 + 1024 + 1024 + 24 * 16 + 3072 + 3072) * sizeof(uint16_t);

class AttentionCache {
public:
    AttentionCache(const std::string& weights, const std::string& rotations) {
        const char* dir = std::getenv("STRATA_INK_FV51_ATTN_CACHE_DIR");
        if (!dir || !*dir) return;
        try {
            std::string header = "STRATAFV51ATTN1\n";
            for (const auto* path : {&weights, &rotations}) {
                const auto file = std::filesystem::canonical(*path);
                header += file.generic_string() + '\n' +
                    std::to_string(std::filesystem::file_size(file)) + '\n' +
                    std::to_string(std::filesystem::last_write_time(file).time_since_epoch().count()) + '\n';
            }
            std::filesystem::create_directories(dir);
            path_ = std::filesystem::path(dir) / "fv51-attention-v1.bin";
            in_.open(path_, std::ios::binary | std::ios::ate);
            if (in_.tellg() == static_cast<std::streamoff>(header.size() + kAttentionCacheBytes)) {
                std::string existing(header.size(), '\0');
                in_.seekg(0);
                if (in_.read(existing.data(), existing.size()) && existing == header) {
                    std::fprintf(stderr, "[FV51] loading cached attention weights\n");
                    return;
                }
            }
            in_.close();
            const auto time = std::chrono::steady_clock::now().time_since_epoch().count();
            temporary_ = path_;
            temporary_ += "." + std::to_string(time) + ".part";
            out_.open(temporary_, std::ios::binary | std::ios::trunc);
            if (out_) out_.write(header.data(), header.size());
        } catch (const std::filesystem::filesystem_error& ex) {
            std::fprintf(stderr, "[FV51] attention cache unavailable: %s\n", ex.what());
        }
    }

    ~AttentionCache() {
        if (temporary_.empty()) return;
        out_.close();
        std::error_code ec;
        std::filesystem::remove(temporary_, ec);
    }

    bool read(uint8_t* dst, size_t bytes) {
        return in_.is_open() && static_cast<bool>(in_.read(reinterpret_cast<char*>(dst), bytes));
    }

    void write(const uint8_t* src, size_t bytes) {
        if (out_.is_open() && out_.write(reinterpret_cast<const char*>(src), bytes)) written_ += bytes;
    }

    void commit() {
        if (written_ != kAttentionCacheBytes || !out_) return;
        out_.close();
        if (!out_) return;
        std::error_code ec;
        std::filesystem::rename(temporary_, path_, ec);
        if (ec) std::fprintf(stderr, "[FV51] attention cache publish failed: %s\n", ec.message().c_str());
        else std::fprintf(stderr, "[FV51] cached attention weights\n");
    }

private:
    std::ifstream in_;
    std::ofstream out_;
    std::filesystem::path path_, temporary_;
    size_t written_ = 0;
};

float fv51_bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Read a whole small file (sidecars other than the vocab blob).
bool read_whole_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "FV51: cannot open " + path;
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

// Read-only mapping of a large file (the weights blob and the vocab sidecar).
struct MappedFile {
    const uint8_t* base = nullptr;
    uint64_t size = 0;
#if defined(_WIN32)
    HANDLE file = nullptr;
    HANDLE mapping = nullptr;
#else
    int fd = -1;
#endif

    ~MappedFile() { close(); }

    bool open(const std::string& path, std::string& err) {
#if defined(_WIN32)
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            err = "FV51: cannot open " + path;
            return false;
        }
        LARGE_INTEGER sz {};
        if (!GetFileSizeEx(file, &sz)) {
            err = "FV51: cannot size " + path;
            close();
            return false;
        }
        size = static_cast<uint64_t>(sz.QuadPart);
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) {
            err = "FV51: cannot map " + path;
            close();
            return false;
        }
        base = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!base) {
            err = "FV51: cannot view " + path;
            close();
            return false;
        }
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "FV51: cannot open " + path;
            return false;
        }
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            err = "FV51: cannot size " + path;
            close();
            return false;
        }
        size = static_cast<uint64_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "FV51: cannot map " + path;
            close();
            return false;
        }
        base = static_cast<const uint8_t*>(p);
#endif
        return true;
    }

    void close() {
#if defined(_WIN32)
        if (base) UnmapViewOfFile(base);
        if (mapping) CloseHandle(mapping);
        if (file && file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (base && size) munmap(const_cast<uint8_t*>(base), size);
        if (fd >= 0) ::close(fd);
#endif
        base = nullptr;
        size = 0;
#if defined(_WIN32)
        file = nullptr;
        mapping = nullptr;
#else
        fd = -1;
#endif
    }
};

// One 256-weight super-block encoded as S2_K / S3_K (the low-bit codes have no encoder in
// ink_gguf_transcode.h, which covers S4_K / S6_K / S8_K). Layout per the .strata v1.0 S_K
// wire format: 6 B header (fp16 D + 4 x u8 subgroup scales) then the packed q indices; a
// decoded value is (q - half) * D * (u_g / 255), half = (levels - 1) / 2.
void encode_sb_lowbit(const float* w, int bits, uint8_t* dst) {
    const int levels = 1 << bits;
    const float half = static_cast<float>(levels - 1) / 2.0f;
    const size_t sb_bytes = bits == 2 ? 70 : 102;
    float amax_sub[4];
    float amax_sb = 0.0f;
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(w[g * 64 + j]));
        amax_sub[g] = amax;
        amax_sb = std::max(amax_sb, amax);
    }
    if (!(amax_sb > 0.0f)) {
        std::memset(dst, 0, sb_bytes);
        return;
    }
    const uint16_t d_bits = transcode::f32_to_fp16_bits(amax_sb / half);
    const float D = transcode::fp16_bits_to_f32(d_bits);
    uint8_t u[4];
    for (int g = 0; g < 4; ++g) {
        int ug = static_cast<int>(std::lround(amax_sub[g] / amax_sb * 255.0f));
        ug = std::max(0, std::min(255, ug));
        if (amax_sub[g] > 0.0f && ug < 1) ug = 1;
        u[g] = static_cast<uint8_t>(ug);
    }
    std::memcpy(dst, &d_bits, 2);
    std::memcpy(dst + 2, u, 4);
    uint8_t* pl = dst + 6;
    uint8_t q[256];
    for (int g = 0; g < 4; ++g) {
        const float eff = D * static_cast<float>(u[g]) * (1.0f / 255.0f);
        const float inv = eff > 0.0f ? 1.0f / eff : 0.0f;
        for (int j = 0; j < 64; ++j) {
            const int qi = static_cast<int>(std::floor(w[g * 64 + j] * inv + half + 0.5f));
            q[g * 64 + j] = static_cast<uint8_t>(std::max(0, std::min(levels - 1, qi)));
        }
    }
    if (bits == 2) {
        for (int b = 0; b < 64; ++b) {
            pl[b] = static_cast<uint8_t>(q[4 * b + 0] | (q[4 * b + 1] << 2) |
                                         (q[4 * b + 2] << 4) | (q[4 * b + 3] << 6));
        }
    } else {  // bits == 3
        for (int b = 0; b < 64; ++b) {
            uint8_t lo = 0;
            for (int j = 0; j < 4; ++j) lo |= static_cast<uint8_t>((q[4 * b + j] & 0x03) << (2 * j));
            pl[b] = lo;
        }
        for (int b = 0; b < 32; ++b) {
            uint8_t hi = 0;
            for (int j = 0; j < 8; ++j) hi |= static_cast<uint8_t>(((q[8 * b + j] >> 2) & 0x01) << j);
            pl[64 + b] = hi;
        }
    }
}

// Encode one row (n a multiple of 256) with the selected expert code. S4_K / S6_K / S8_K go
// through the shared transcode encoder (bit-for-bit with the GPU kernels); S2_K / S3_K use
// the low-bit encoder above.
void encode_row_sk(const float* row, size_t n, uint8_t code, uint8_t* dst) {
    const size_t n_sb = n / 256;
    if (code == static_cast<uint8_t>(strata::quant::sk::SkCode::S2_K)) {
        for (size_t s = 0; s < n_sb; ++s) encode_sb_lowbit(row + s * 256, 2, dst + s * 70);
    } else if (code == static_cast<uint8_t>(strata::quant::sk::SkCode::S3_K)) {
        for (size_t s = 0; s < n_sb; ++s) encode_sb_lowbit(row + s * 256, 3, dst + s * 102);
    } else {
        const auto sk = static_cast<strata::quant::sk::SkCode>(code);
        const size_t sb = strata::quant::sk::superblock_bytes(sk);
        for (size_t s = 0; s < n_sb; ++s) transcode::encode_sk_superblock(row + s * 256, sk, dst + s * sb);
    }
}

// out[r, c] = sum_k W[r, k] * MT[k, c], where MT is the pre-transposed rotation
// (MT[k*K + c] = M[c*K + k]), i.e. out = W @ M^T. Blocked over rows so the rotation matrix
// stays cache-resident across the row block.
void unrotate_into(const float* W, float* out, int R, int K, const float* MT, bool parallel = false) {
    const int IB = 32;
    const auto unrotate_block = [&](int i0, std::vector<float>& acc) {
        const int nb = std::min(IB, R - i0);
        std::fill(acc.begin(), acc.begin() + static_cast<size_t>(nb) * K, 0.0f);
        for (int k = 0; k < K; ++k) {
            const float* mrow = MT + static_cast<size_t>(k) * K;
            for (int i = 0; i < nb; ++i) {
                const float w = W[static_cast<size_t>(i0 + i) * K + k];
                if (w == 0.0f) continue;
                float* a = acc.data() + static_cast<size_t>(i) * K;
                for (int c = 0; c < K; ++c) a[c] += w * mrow[c];
            }
        }
        std::memcpy(out + static_cast<size_t>(i0) * K, acc.data(), static_cast<size_t>(nb) * K * sizeof(float));
    };
#ifdef _OPENMP
    // Attention rows are independent. Expert conversion already has its own workers.
    if (parallel) {
        #pragma omp parallel
        {
            std::vector<float> acc(static_cast<size_t>(IB) * K);
            #pragma omp for schedule(static)
            for (int i0 = 0; i0 < R; i0 += IB) unrotate_block(i0, acc);
        }
        return;
    }
#else
    (void)parallel;
#endif
    std::vector<float> acc(static_cast<size_t>(IB) * K);
    for (int i0 = 0; i0 < R; i0 += IB) unrotate_block(i0, acc);
}

// Trellis decode of one side into a rotated [rows, columns] f32 matrix.
template <int Rate>
void trellis_decode_side(const uint8_t* tiles, uint64_t tiles_per_expert, uint32_t rows, uint32_t columns,
                         const float* alpha, const float* codebook, float* out) {
    const uint32_t col_tiles = columns / fv51::columns_per_tile;
    for (uint64_t t = 0; t < tiles_per_expert; ++t) {
        const uint8_t* tile = tiles + t * (18 * Rate);
        const uint32_t row = static_cast<uint32_t>(t / col_tiles);
        const uint32_t cb = (t % col_tiles) * fv51::columns_per_tile;
        const float a = alpha[row];
        float* dst = out + static_cast<size_t>(row) * columns + cb;
        for (int s = 0; s < fv51::symbols_per_tile; ++s) {
            const unsigned state = fv51::state<Rate>(tile, s);
            const float* v = codebook + static_cast<size_t>(state) * 4;
            dst[4 * s + 0] = v[0] * a;
            dst[4 * s + 1] = v[1] * a;
            dst[4 * s + 2] = v[2] * a;
            dst[4 * s + 3] = v[3] * a;
        }
    }
}

void trellis_decode(const uint8_t* tiles, uint64_t tiles_per_expert, uint32_t rows, uint32_t columns,
                    const float* alpha, const float* codebook, float* out, int rate) {
    switch (rate) {
        case 4: trellis_decode_side<4>(tiles, tiles_per_expert, rows, columns, alpha, codebook, out); break;
        case 5: trellis_decode_side<5>(tiles, tiles_per_expert, rows, columns, alpha, codebook, out); break;
        case 6: trellis_decode_side<6>(tiles, tiles_per_expert, rows, columns, alpha, codebook, out); break;
        case 7: trellis_decode_side<7>(tiles, tiles_per_expert, rows, columns, alpha, codebook, out); break;
        case 8: trellis_decode_side<8>(tiles, tiles_per_expert, rows, columns, alpha, codebook, out); break;
        default: throw std::runtime_error("FV51: unsupported expert rate " + std::to_string(rate));
    }
}

uint8_t selected_sk_code() {
    using SkCode = strata::quant::sk::SkCode;
    uint8_t code = static_cast<uint8_t>(SkCode::S2_K);
    if (const char* e = std::getenv("STRATA_INK_FV51_SK_CODE")) {
        const int v = std::atoi(e);
        if (v == 2) code = static_cast<uint8_t>(SkCode::S2_K);
        else if (v == 3) code = static_cast<uint8_t>(SkCode::S3_K);
        else if (v == 4) code = static_cast<uint8_t>(SkCode::S4_K);
        else if (v == 6) code = static_cast<uint8_t>(SkCode::S6_K);
        else if (v == 8) code = static_cast<uint8_t>(SkCode::S8_K);
    }
    return code;
}

}  // namespace

// ---------------------------------------------------------------------------

struct Fv51Adapter::Impl {
    MappedFile weights;
    std::string weights_path;  // for the expert-body disk cache beside the weights
    std::unique_ptr<fv51::Directory> directory;
    MappedFile vocab;
    const uint16_t* embed_w = nullptr;   // [200058, 2304] bf16
    const uint16_t* head_w = nullptr;    // [200058, 2304] bf16

    std::vector<uint8_t> rot_blob;                    // rotations sidecar, whole
    std::vector<float> codebook;                      // exp_lut_i8 expanded [65536, 4]
    std::map<std::pair<int, char>, std::pair<int, uint64_t>> rot_index;  // (layer, side) -> (K, offset)

    uint8_t sk_code = static_cast<uint8_t>(strata::quant::sk::SkCode::S2_K);

    std::vector<uint8_t> sec1;
    std::vector<float> bias_rows;  // bias/e_score_correction_bias [24, 128] f32
    // Points at Fv51Adapter::expert_dir (set before open); filled by build_expert_dir.
    std::vector<strata::artifact::StrataExpertEntry>* expert_dir = nullptr;

    // One-layer expert cache (the runner reads a layer's bodies back to back). Mutable:
    // read_expert_body is const and fills the cache on demand.
    mutable int cache_layer = -1;
    mutable std::vector<std::vector<uint8_t>> cache_bodies;
    mutable std::vector<float> mt_gu;   // [2304, 2304] transposed rotation for the cached layer
    mutable std::vector<float> mt_dn;   // [1152, 1152]

    bool open(const std::string& path, InkManifest& m, std::vector<int>& dir_index_of,
              std::vector<uint16_t>& vram_load_order, std::string& err, bool keep_tokenizer);
    bool build_trunk(InkManifest& m, const std::string& rotations, std::string& err);
    void build_expert_dir(std::vector<int>& dir_index_of, std::vector<uint16_t>& vram_load_order);
    bool load_rotations(const std::string& path, std::string& err);
    bool load_codebooks(const std::string& path, std::string& err);
    bool load_vocab(std::string& err);
    bool decode_side_entry(const std::string& name, std::vector<float>& out,
                           std::vector<int64_t>& shape, std::string& err) const;
    bool decode_nf4_attention(const std::string& section, std::vector<float>& out, std::string& err) const;
    void ensure_layer(int il, std::string& err) const;
    bool decode_expert_body_impl(int il, int e, std::vector<uint8_t>& body, const uint8_t* wbase,
                                 uint64_t wsize, const fv51::Directory* dir, const std::vector<float>* cb,
                                 uint8_t code, const std::vector<float>& mt_gu,
                                 const std::vector<float>& mt_dn) const;
    const fv51::Directory::Entry& side_entry(const std::string& name) const {
        return directory->entry("side", name);
    }
};

bool Fv51Adapter::is_fv51_path(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8] = {};
    in.read(magic, 8);
    return in.gcount() == 8 && std::string_view(magic, 8) == "FERMV510";
}

Fv51Adapter::Fv51Adapter() : d_(std::make_unique<Impl>()) {}
Fv51Adapter::~Fv51Adapter() = default;

bool Fv51Adapter::open_impl(const std::string& path, InkManifest& m, std::vector<int>& dir_index_of,
                            std::vector<uint16_t>& vram_load_order, std::string& err, bool keep_tokenizer) {
    d_->expert_dir = &expert_dir;
    try {
        return d_->open(path, m, dir_index_of, vram_load_order, err, keep_tokenizer);
    } catch (const std::exception& ex) {
        err = std::string("FV51: ") + ex.what();
        return false;
    } catch (...) {
        err = "FV51: unknown error opening the model";
        return false;
    }
}

bool Fv51Adapter::read_section1(std::vector<uint8_t>& out, std::string& err) const {
    (void)err;
    out = d_->sec1;
    return true;
}

struct Fv51ColdExperts::Impl {
    struct Projection {
        std::span<const uint8_t> packed;
        std::vector<float> scales;
        unsigned rate = 0;
    };
    struct Layer {
        std::vector<uint16_t> gate_rotation, down_rotation;
        struct Expert { Projection gate, down; };
        std::vector<Expert> experts;
    };
    MappedFile weights;
    std::vector<float> codebook;
    std::vector<Layer> layers;
    std::vector<std::unique_ptr<MappedFile>> sk_layers;
    uint32_t sk_body_bytes = 0;
};

Fv51ColdExperts::Fv51ColdExperts() : d_(std::make_unique<Impl>()) {}
Fv51ColdExperts::~Fv51ColdExperts() = default;

std::unique_ptr<Fv51ColdExperts> Fv51Adapter::make_cold_experts(std::string& err) const {
    if (!strata::ink::host_avx2::available()) {
        err = "FV51 packed cold experts require AVX2, FMA, and F16C";
        return {};
    }
    try {
        auto cold = std::make_unique<Fv51ColdExperts>();
        auto& dst = *cold->d_;
        if (!dst.weights.open(d_->weights_path, err)) return {};
        dst.codebook = d_->codebook;
        dst.layers.resize(kNPhys);
        const std::span<const uint8_t> weights(dst.weights.base, dst.weights.size);
        auto load_rotation = [&](int layer, char side, int width, std::vector<uint16_t>& out) {
            const auto [dimension, offset] = d_->rot_index.at({layer, side});
            if (dimension != width) throw std::runtime_error("FV51: packed expert rotation shape mismatch");
            const auto* input = reinterpret_cast<const uint16_t*>(d_->rot_blob.data() + offset);
            out.resize(static_cast<size_t>(width) * width);
            // W_canonical = W_packed * M^T, so rotate the activation by M^T.
            for (int row = 0; row < width; ++row)
                for (int col = 0; col < width; ++col)
                    out[static_cast<size_t>(row) * width + col] = input[static_cast<size_t>(col) * width + row];
        };
        auto load_projection = [&](int layer, int expert, bool gate, Fv51ColdExperts::Impl::Projection& out) {
            const auto view = d_->directory->expert(weights, layer, gate, expert);
            const unsigned columns = gate ? kHidden : kInter;
            if (view.rows != kHidden || view.columns != columns)
                throw std::runtime_error("FV51: packed cold projection shape mismatch");
            out.packed = weights.subspan(view.packed.offset, view.packed.size);
            out.rate = view.rate;
            out.scales.resize(view.rows);
            const uint8_t* raw = weights.data() + view.scales_f16.offset;
            for (unsigned row = 0; row < view.rows; ++row) {
                uint16_t half;
                std::memcpy(&half, raw + row * sizeof(half), sizeof(half));
                out.scales[row] = transcode::fp16_bits_to_f32(half);
            }
        };
        for (int layer = 0; layer < kNPhys; ++layer) {
            auto& out = dst.layers[layer];
            load_rotation(layer, 'g', kHidden, out.gate_rotation);
            load_rotation(layer, 'd', kInter, out.down_rotation);
            out.experts.resize(kNExperts);
            for (int expert = 0; expert < kNExperts; ++expert) {
                load_projection(layer, expert, true, out.experts[expert].gate);
                load_projection(layer, expert, false, out.experts[expert].down);
            }
        }
        const char* mapped_sk = std::getenv("STRATA_INK_FV51_MAP_SK");
        const char* cache_enabled = std::getenv("STRATA_INK_FV51_CACHE");
        if (mapped_sk && std::strcmp(mapped_sk, "1") == 0 && (!cache_enabled || cache_enabled[0] != '0')) {
            std::vector<std::unique_ptr<MappedFile>> layers;
            const auto code = static_cast<strata::quant::sk::SkCode>(d_->sk_code);
            uint32_t dn_offset = 0;
            transcode::transcoded_sk_expert_layout(code, code, kHidden, kInter, dn_offset, dst.sk_body_bytes);
            for (int layer = 0; layer < kNPhys; ++layer) {
                auto mapped = std::make_unique<MappedFile>();
                std::string map_err;
                if (!mapped->open(expert_cache_path(d_->weights_path, layer, d_->sk_code).string(), map_err) ||
                    !valid_expert_cache(mapped->base, mapped->size, layer, d_->sk_code,
                                        dst.sk_body_bytes, dst.weights.size)) break;
                layers.push_back(std::move(mapped));
            }
            if (layers.size() == kNPhys) dst.sk_layers.swap(layers);
            else std::fprintf(stderr, "[FV51] incomplete S_K disk cache; using the host expert arena\n");
        }
        return cold;
    } catch (const std::exception& ex) {
        err = std::string("FV51: cannot prepare packed cold experts: ") + ex.what();
        return {};
    }
}

bool Fv51ColdExperts::has_mapped_sk() const noexcept { return !d_->sk_layers.empty(); }

const uint8_t* Fv51ColdExperts::mapped_sk_body(int layer, int expert) const noexcept {
    return d_->sk_layers[layer]->base + kExpertCacheHeader + size_t(expert) * d_->sk_body_bytes;
}

void Fv51ColdExperts::rotate_gate(int layer, const float* input, float* rotated) const noexcept {
    strata::ink::host_avx2::rotate_fv51(d_->layers[layer].gate_rotation.data(), input, rotated, kHidden);
}

bool Fv51ColdExperts::evaluate(int layer, int expert, const float* rotated, float* output,
                              float situ_beta, float situ_limit) const noexcept {
    const auto& physical = d_->layers[layer];
    const auto& weights = physical.experts[expert];
    float gate_up[kHidden], activated[kInter], rotated_down[kInter];
    if (!fv51::project_host(weights.gate.packed, weights.gate.scales, d_->codebook,
                            {rotated, kHidden}, gate_up, weights.gate.rate)) return false;
    for (int i = 0; i < kInter; ++i) {
        const float gate = gate_up[i];
        const float up = gate_up[kInter + i];
        const float sig = 1.0f / (1.0f + std::exp(-gate));
        activated[i] = (situ_beta * std::tanh(gate / situ_beta) * sig) *
                       (situ_limit * std::tanh(up / situ_limit));
    }
    strata::ink::host_avx2::rotate_fv51(physical.down_rotation.data(), activated, rotated_down, kInter);
    return fv51::project_host(weights.down.packed, weights.down.scales, d_->codebook,
                              rotated_down, {output, kHidden}, weights.down.rate);
}

bool Fv51Adapter::read_expert_body(size_t dir_index, int n_experts, std::vector<uint8_t>& out,
                                   std::string& err) const {
    const int il = static_cast<int>(dir_index) / n_experts;
    const int e = static_cast<int>(dir_index) % n_experts;
    try {
        d_->ensure_layer(il, err);
    } catch (const std::exception& ex) {
        err = std::string("FV51: ") + ex.what();
        return false;
    }
    if (!err.empty() || e < 0 || e >= static_cast<int>(d_->cache_bodies.size())) {
        if (err.empty()) err = "FV51: expert index out of range";
        return false;
    }
    out = d_->cache_bodies[static_cast<size_t>(e)];
    return true;
}

// ---------------------------------------------------------------------------

bool Fv51Adapter::Impl::open(const std::string& path, InkManifest& m, std::vector<int>& dir_index_of,
                             std::vector<uint16_t>& vram_load_order, std::string& err, bool keep_tokenizer) {
    if (!std::getenv("STRATA_INK_EXPERIMENTAL_FV51")) {
        err = "FV51: native Neutrino-2 support is experimental; set STRATA_INK_EXPERIMENTAL_FV51=1";
        return false;
    }
    sk_code = selected_sk_code();

    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        err = "FV51: cannot size " + path;
        return false;
    }
    if (!weights.open(path, err)) return false;
    weights_path = path;

    // Manifest header: 44 B prefix + zlib-compressed JSON directory.
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            err = "FV51: cannot reopen " + path;
            return false;
        }
        char prefix[44];
        in.read(prefix, sizeof(prefix));
        if (in.gcount() != 44 || std::string_view(prefix, 8) != "FERMV510") {
            err = "FV51: not a server weight file";
            return false;
        }
        uint32_t packed_bytes = 0;
        for (unsigned i = 0; i < 4; ++i) packed_bytes |= static_cast<uint32_t>(static_cast<uint8_t>(prefix[8 + i])) << (8 * i);
        std::vector<uint8_t> header(static_cast<size_t>(44) + packed_bytes);
        in.clear();
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
            err = "FV51: truncated directory";
            return false;
        }
        directory = std::make_unique<fv51::Directory>(
            fv51::Directory::read(std::span<const uint8_t>(header), file_size));
    }

    // Sidecars beside the weights file.
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    std::string rot_path, cb_path, vocab_path;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string n = ent.path().filename().string();
        auto ends = [&](const char* s) { return n.size() >= std::strlen(s) && n.compare(n.size() - std::strlen(s), std::strlen(s), s) == 0; };
        if (ends("-rotations.f16")) rot_path = ent.path().string();
        else if (ends("-codebooks.f32")) cb_path = ent.path().string();
        else if (ends("-vocab.bf16")) vocab_path = ent.path().string();
    }
    if (rot_path.empty() || cb_path.empty() || vocab_path.empty()) {
        err = "FV51: needs -rotations.f16, -codebooks.f32 and -vocab.bf16 sidecars beside the weights file";
        return false;
    }
    if (!load_rotations(rot_path, err)) return false;
    std::fprintf(stderr, "FV51DBG: rotations loaded\n");
    if (!load_codebooks(cb_path, err)) return false;
    std::fprintf(stderr, "FV51DBG: codebooks loaded\n");
    if (!vocab.open(vocab_path, err)) return false;
    if (!load_vocab(err)) return false;
    std::fprintf(stderr, "FV51DBG: vocab loaded\n");

    // Config: the InkCfg defaults are the Inkling-2-Mini / Neutrino-2 hyperparameters.
    m.format = "fv51_server";
    m.arch = "inkling2";
    m.build = "FV51-native";
    m.c.is_swa.assign(kNPhys, 1);
    for (int il = 5; il < kNPhys; il += 6) m.c.is_swa[il] = 0;  // layers 5, 11, 17, 23 are global
    m.c.build_visit_schedule();

    if (!build_trunk(m, rot_path, err)) return false;
    std::fprintf(stderr, "FV51DBG: trunk built (%zu bytes)\n", sec1.size());
    build_expert_dir(dir_index_of, vram_load_order);
    std::fprintf(stderr, "FV51DBG: expert dir built (%zu entries)\n", expert_dir->size());

    if (keep_tokenizer) {
        for (const auto& cand : {dir / "tokenizer.json", dir / "tokenizer" / "tokenizer.json"}) {
            std::vector<uint8_t> blob;
            if (read_whole_file(cand.string(), blob, err)) {
                m.tokenizer_json.assign(reinterpret_cast<const char*>(blob.data()), blob.size());
                break;
            }
            err.clear();
        }
        for (const auto& cand : {dir / "chat_template.jinja", dir / "tokenizer" / "chat_template.jinja"}) {
            std::vector<uint8_t> blob;
            if (read_whole_file(cand.string(), blob, err)) {
                m.chat_template.assign(reinterpret_cast<const char*>(blob.data()), blob.size());
                break;
            }
            err.clear();
        }
    }
    return true;
}

bool Fv51Adapter::Impl::load_rotations(const std::string& path, std::string& err) {
    if (!read_whole_file(path, rot_blob, err)) return false;
    if (rot_blob.size() < 18 || std::string_view(reinterpret_cast<const char*>(rot_blob.data()), 14) != "STRATAFV51ROT\x01") {
        err = "FV51: bad rotations sidecar magic";
        return false;
    }
    uint32_t count = 0;
    std::memcpy(&count, rot_blob.data() + 14, 4);
    size_t off = 18;
    for (uint32_t i = 0; i < count; ++i) {
        if (off + 12 > rot_blob.size()) {
            err = "FV51: truncated rotations sidecar";
            return false;
        }
        uint32_t li = 0, K = 0;
        std::memcpy(&li, rot_blob.data() + off, 4);
        std::memcpy(&K, rot_blob.data() + off + 4, 4);
        const char side0 = reinterpret_cast<const char*>(rot_blob.data() + off + 8)[0];
        const uint64_t data_off = off + 10;
        if (data_off + static_cast<uint64_t>(K) * K * 2 > rot_blob.size()) {
            err = "FV51: rotations sidecar record out of bounds";
            return false;
        }
        rot_index[{static_cast<int>(li), side0}] = {static_cast<int>(K), data_off};
        off = data_off + static_cast<size_t>(K) * K * 2;
    }
    for (int li = 0; li < kNPhys; ++li) {
        // 'g'/'d': expert gu/dn. 'a': shared attention rotation (q/k/v/o_gate/rpb, K=2304).
        // 'o': o_proj rotation (K=3072). Regenerate the sidecar with fv51_extract_native.py.
        if (!rot_index.count({li, 'g'}) || !rot_index.count({li, 'd'}) ||
            !rot_index.count({li, 'a'}) || !rot_index.count({li, 'o'})) {
            err = "FV51: rotations sidecar missing sides for layer " + std::to_string(li);
            return false;
        }
    }
    return true;
}

bool Fv51Adapter::Impl::load_codebooks(const std::string& path, std::string& err) {
    std::vector<uint8_t> blob;
    if (!read_whole_file(path, blob, err)) return false;
    if (blob.size() < 17 || std::string_view(reinterpret_cast<const char*>(blob.data()), 13) != "STRATAFV51CB\x01") {
        err = "FV51: bad codebooks sidecar magic";
        return false;
    }
    uint32_t count = 0;
    std::memcpy(&count, blob.data() + 13, 4);
    size_t off = 17;
    for (uint32_t i = 0; i < count; ++i) {
        if (off + 4 > blob.size()) {
            err = "FV51: truncated codebooks sidecar";
            return false;
        }
        uint32_t nlen = 0;
        std::memcpy(&nlen, blob.data() + off, 4);
        off += 4;
        if (off + nlen + 8 > blob.size()) {
            err = "FV51: codebooks sidecar name out of bounds";
            return false;
        }
        const std::string name(reinterpret_cast<const char*>(blob.data() + off), nlen);
        off += nlen;
        uint32_t a = 0, b = 0;
        std::memcpy(&a, blob.data() + off, 4);
        std::memcpy(&b, blob.data() + off + 4, 4);
        off += 8;
        if (off + static_cast<size_t>(a) * b * 4 > blob.size()) {
            err = "FV51: codebook table out of bounds";
            return false;
        }
        if (name == "exp_lut_i8") {
            codebook.resize(static_cast<size_t>(a) * b);
            std::memcpy(codebook.data(), blob.data() + off, codebook.size() * 4);
            if (a != 65536 || b != 4) {
                err = "FV51: unexpected expert codebook shape";
                return false;
            }
        }
        off += static_cast<size_t>(a) * b * 4;
    }
    if (codebook.empty()) {
        err = "FV51: codebooks sidecar has no exp_lut_i8 table";
        return false;
    }
    return true;
}

bool Fv51Adapter::Impl::load_vocab(std::string& err) {
    if (vocab.size < 20) {
        err = "FV51: vocab sidecar too small";
        return false;
    }
    if (std::string_view(reinterpret_cast<const char*>(vocab.base), 16) != "STRATAFV51VOCAB\x01") {
        err = "FV51: bad vocab sidecar magic";
        return false;
    }
    uint32_t count = 0;
    std::memcpy(&count, vocab.base + 16, 4);
    if (count != 2) {
        err = "FV51: vocab sidecar must hold embed and head";
        return false;
    }
    uint64_t off = 20;
    for (int which = 0; which < 2; ++which) {
        if (off + 8 > vocab.size) {
            err = "FV51: truncated vocab sidecar";
            return false;
        }
        uint32_t rows = 0, cols = 0;
        std::memcpy(&rows, vocab.base + off, 4);
        std::memcpy(&cols, vocab.base + off + 4, 4);
        if (rows != kVocabUnpadded || cols != kHidden) {
            err = "FV51: vocab sidecar shape mismatch";
            return false;
        }
        const uint64_t data_off = off + 8;
        if (data_off + static_cast<uint64_t>(rows) * cols * 2 > vocab.size) {
            err = "FV51: vocab sidecar data out of bounds";
            return false;
        }
        const uint16_t* w = reinterpret_cast<const uint16_t*>(vocab.base + data_off);
        if (which == 0) embed_w = w;
        else head_w = w;
        off = data_off + static_cast<uint64_t>(rows) * cols * 2;
    }
    return true;
}

// Decode one "side" entry to f32. Returns the tensor in row-major order plus its shape.
bool Fv51Adapter::Impl::decode_side_entry(const std::string& name, std::vector<float>& out,
                                          std::vector<int64_t>& shape, std::string& err) const {
    const auto& ent = side_entry(name);
    const JVal& meta = ent.metadata;
    const std::string mode = meta.at("mode").str();
    shape.clear();
    for (const auto& ax : meta.at("shape").a) shape.push_back(ax.i());
    int64_t numel = 1;
    for (int64_t s : shape) numel *= s;
    if (mode == "native") {
        const std::string dtype = meta.at("dtype").str();
        out.resize(static_cast<size_t>(numel));
        const uint8_t* src = weights.base + ent.range.offset;
        if (dtype == "torch.float32") {
            std::memcpy(out.data(), src, static_cast<size_t>(numel) * 4);
        } else if (dtype == "torch.bfloat16") {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < numel; ++i) out[static_cast<size_t>(i)] = fv51_bf16_to_f32(h[i]);
        } else {
            err = "FV51: unsupported side dtype " + dtype;
            return false;
        }
        return true;
    }
    if (mode == "q8_g64") {
        const int64_t q_len = meta.at("q_len").i();
        const int64_t gsize = meta.at("gsize").i();
        if (shape.size() != 2 || shape[1] % gsize != 0) {
            err = "FV51: q8_g64 side entry has an unexpected shape";
            return false;
        }
        const int64_t rows = shape[0], cols = shape[1];
        const int64_t ng = cols / gsize;
        out.resize(static_cast<size_t>(numel));
        const uint8_t* q = weights.base + ent.range.offset;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(q + q_len);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const float scale = transcode::fp16_bits_to_f32(sc[r * ng + g]);
                for (int64_t j = 0; j < gsize; ++j) {
                    out[static_cast<size_t>(r * cols + g * gsize + j)] =
                        (static_cast<float>(q[r * cols + g * gsize + j]) - 127.0f) * scale;
                }
            }
        }
        return true;
    }
    err = "FV51: unknown side mode " + mode;
    return false;
}

// Decode one attention "v51_nf" projection group (section) to f32 [rows, cols].
// Two variants share the section layout: 4-bit nibbles (low first) at gsize 128, and
// 5-bit LSB-first packed values at gsize 64 (the deeper layers' k/v). Deeper layers'
// q/o_proj may carry an EORA low-rank correction (eora_A [rows, r] fp16, eora_B [r, cols]
// fp16) that is added to the dequantized matrix: W_eff = W + A @ B.
bool Fv51Adapter::Impl::decode_nf4_attention(const std::string& section, std::vector<float>& out,
                                             std::string& err) const {
    const auto& shape_e = directory->entry(section, "shape");
    const auto& gsize_e = directory->entry(section, "gsize");
    const auto& bits_e = directory->entry(section, "bits");
    const auto& q_e = directory->entry(section, "q");
    const auto& sc_e = directory->entry(section, "sc");
    if (shape_e.metadata.t != JVal::ARR || shape_e.metadata.a.size() != 2) {
        err = "FV51: attention shape descriptor missing";
        return false;
    }
    const int64_t rows = shape_e.metadata[0].i();
    const int64_t cols = shape_e.metadata[1].i();
    const int64_t gsize = gsize_e.metadata.i();
    const int bits = static_cast<int>(bits_e.metadata.i());
    if (bits != 4 && bits != 5) {
        err = "FV51: unsupported attention bit width " + std::to_string(bits);
        return false;
    }
    const uint64_t q_expect = bits == 4 ? static_cast<uint64_t>(rows) * cols / 2
                                        : static_cast<uint64_t>(rows) * cols * 5 / 8;
    if (q_e.range.size != q_expect ||
        sc_e.range.size != static_cast<uint64_t>(rows) * (cols / gsize) * 2) {
        err = "FV51: attention payload size mismatch in " + section + " (bits " + std::to_string(bits) +
              ", q " + std::to_string(q_e.range.size) + " vs " + std::to_string(q_expect) + ")";
        return false;
    }
    // FV51 debug: optional raw payload dump (STRATA_FV51_NF4RAW=<path>)
    const char* nf4raw = std::getenv("STRATA_FV51_NF4RAW");
    if (nf4raw) {
        const bool has_eora0 = directory->has_entry(section, "eora_A") && directory->has_entry(section, "eora_B");
        const int64_t rank0 = has_eora0 ? directory->entry(section, "eora_A").metadata[1].i() : 0;
        std::vector<uint8_t> rec;
        auto put_u32 = [&](uint32_t x) {
            rec.push_back(uint8_t(x & 0xFF)); rec.push_back(uint8_t((x >> 8) & 0xFF));
            rec.push_back(uint8_t((x >> 16) & 0xFF)); rec.push_back(uint8_t((x >> 24) & 0xFF));
        };
        put_u32(static_cast<uint32_t>(section.size()));
        for (char ch : section) rec.push_back(static_cast<uint8_t>(ch));
        put_u32(static_cast<uint32_t>(rows)); put_u32(static_cast<uint32_t>(cols));
        put_u32(static_cast<uint32_t>(gsize)); put_u32(static_cast<uint32_t>(bits));
        put_u32(static_cast<uint32_t>(q_e.range.size)); put_u32(static_cast<uint32_t>(sc_e.range.size));
        put_u32(has_eora0 ? 1u : 0u); put_u32(static_cast<uint32_t>(rank0));
        const uint8_t* qraw = weights.base + q_e.range.offset;
        const uint8_t* scraw = reinterpret_cast<const uint8_t*>(weights.base + sc_e.range.offset);
        rec.insert(rec.end(), qraw, qraw + q_e.range.size);
        rec.insert(rec.end(), scraw, scraw + sc_e.range.size);
        if (has_eora0) {
            const auto& ea = directory->entry(section, "eora_A");
            const auto& eb = directory->entry(section, "eora_B");
            rec.insert(rec.end(), weights.base + ea.range.offset, weights.base + ea.range.offset + ea.range.size);
            rec.insert(rec.end(), weights.base + eb.range.offset, weights.base + eb.range.offset + eb.range.size);
        }
        FILE* f = std::fopen(nf4raw, "ab");
        if (f) { std::fwrite(rec.data(), 1, rec.size(), f); std::fclose(f); }
    }
    out.assign(static_cast<size_t>(rows) * cols, 0.0f);
    const uint8_t* q = weights.base + q_e.range.offset;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(weights.base + sc_e.range.offset);
    const int64_t ng = cols / gsize;
    const float* cents = bits == 4 ? kNf4 : kNf5;
    if (bits == 4) {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const float scale = transcode::fp16_bits_to_f32(sc[r * ng + g]);
                for (int64_t j = 0; j < gsize; ++j) {
                    const int64_t idx = g * gsize + j;
                    const uint8_t byte = q[r * (cols / 2) + idx / 2];
                    const unsigned nib = (idx & 1) ? (byte >> 4) : (byte & 0x0Fu);
                    out[static_cast<size_t>(r * cols + idx)] = cents[nib] * scale;
                }
            }
        }
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const float scale = transcode::fp16_bits_to_f32(sc[r * ng + g]);
                for (int64_t j = 0; j < gsize; ++j) {
                    const int64_t idx = g * gsize + j;
                    const int64_t bitpos = (r * cols + idx) * 5;
                    const uint64_t byte = static_cast<uint64_t>(bitpos) / 8;
                    const unsigned shift = static_cast<unsigned>(bitpos % 8);
                    const uint32_t b0 = q[byte];
                    const uint32_t b1 = byte + 1 < q_e.range.size ? q[byte + 1] : 0u;
                    const unsigned val = ((b0 | (b1 << 8)) >> shift) & 0x1Fu;
                    out[static_cast<size_t>(r * cols + idx)] = cents[val] * scale;
                }
            }
        }
    }
    // EORA low-rank correction (fp16 A [rows, r], fp16 B [r, cols]).
    if (directory->has_entry(section, "eora_A") && directory->has_entry(section, "eora_B")) {
        const auto& ea = directory->entry(section, "eora_A");
        const auto& eb = directory->entry(section, "eora_B");
        if (ea.metadata.t != JVal::ARR || ea.metadata.a.size() != 2 ||
            eb.metadata.t != JVal::ARR || eb.metadata.a.size() != 2 ||
            eb.metadata[0].i() != ea.metadata[1].i()) {
            err = "FV51: unexpected EORA factor shapes in " + section;
            return false;
        }
        const int64_t rank = ea.metadata[1].i();
        const uint16_t* A = reinterpret_cast<const uint16_t*>(weights.base + ea.range.offset);
        const uint16_t* B = reinterpret_cast<const uint16_t*>(weights.base + eb.range.offset);
        std::vector<float> Bf(static_cast<size_t>(rank) * cols);
        for (int64_t k = 0; k < rank; ++k) {
            for (int64_t c = 0; c < cols; ++c) {
                Bf[static_cast<size_t>(k) * cols + c] = transcode::fp16_bits_to_f32(B[k * cols + c]);
            }
        }
        std::vector<float> Arow(static_cast<size_t>(rank));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t k = 0; k < rank; ++k) Arow[static_cast<size_t>(k)] = transcode::fp16_bits_to_f32(A[r * rank + k]);
            for (int64_t c = 0; c < cols; ++c) {
                float acc = 0.0f;
                for (int64_t k = 0; k < rank; ++k) acc += Arow[static_cast<size_t>(k)] * Bf[static_cast<size_t>(k) * cols + c];
                out[static_cast<size_t>(r * cols + c)] += acc;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------

bool Fv51Adapter::Impl::build_trunk(InkManifest& m, const std::string& rotations, std::string& err) {
    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    auto add_f32 = [&](const std::string& name, const std::vector<float>& vals,
                       const std::vector<int64_t>& shape) {
        const size_t off = align64(sec1.size());
        const size_t nb = vals.size() * sizeof(float);
        sec1.resize(off + nb, 0);
        if (nb) std::memcpy(sec1.data() + off, vals.data(), nb);
        TInfo ti;
        ti.name = name;
        ti.fmt = F_F32;
        ti.shape = shape;
        ti.off = off;
        ti.bytes = nb;
        m.trunk[name] = std::move(ti);
    };
    // A [rows, cols] BF16 matrix copied raw from a bf16 side entry (already bf16 bytes).
    auto add_bf16_mat_raw = [&](const std::string& name, const std::string& side_name, int64_t rows,
                                int64_t cols) -> bool {
        const auto& ent = side_entry(side_name);
        if (ent.metadata.has("dtype") && ent.metadata.at("dtype").str() != "torch.bfloat16") {
            err = "FV51: " + side_name + " is not bf16";
            return false;
        }
        const size_t off = align64(sec1.size());
        const size_t nb = static_cast<size_t>(rows) * cols * 2;
        sec1.resize(off + nb, 0);
        std::memcpy(sec1.data() + off, weights.base + ent.range.offset, nb);
        TInfo ti;
        ti.name = name;
        ti.fmt = F_BF16;
        ti.shape = {rows, cols};
        ti.off = off;
        ti.bytes = nb;
        m.trunk[name] = std::move(ti);
        return true;
    };
    // A bf16 side vector widened to an f32 trunk vector.
    auto add_f32_from_bf16_side = [&](const std::string& name, const std::string& side_name,
                                      const std::vector<int64_t>& shape) {
        std::vector<float> vals;
        std::vector<int64_t> sh;
        if (!decode_side_entry(side_name, vals, sh, err)) return false;
        add_f32(name, vals, shape);
        return true;
    };
    // An f32 side matrix (native or q8_g64) as an f32 trunk tensor.
    auto add_f32_side_mat = [&](const std::string& name, const std::string& side_name,
                                const std::vector<int64_t>& shape) {
        std::vector<float> vals;
        std::vector<int64_t> sh;
        if (!decode_side_entry(side_name, vals, sh, err)) return false;
        add_f32(name, vals, shape);
        return true;
    };

    const int D = kHidden;

    // ---- global tensors ----------------------------------------------------
    {
        // Embedding and unembed: vocab sidecar rows, zero-padded to 201,024.
        auto add_vocab_mat = [&](const std::string& name, const uint16_t* w) {
            const size_t off = align64(sec1.size());
            const size_t nb = static_cast<size_t>(kVocabPadded) * D * 2;
            sec1.resize(off + nb, 0);
            uint16_t* dst = reinterpret_cast<uint16_t*>(sec1.data() + off);
            std::memcpy(dst, w, static_cast<size_t>(kVocabUnpadded) * D * 2);
            TInfo ti;
            ti.name = name;
            ti.fmt = F_BF16;
            ti.shape = {kVocabPadded, D};
            ti.off = off;
            ti.bytes = nb;
            m.trunk[name] = std::move(ti);
        };
        add_vocab_mat("model.llm.embed.weight", embed_w);
        add_vocab_mat("model.llm.unembed.weight", head_w);
    }
    if (!add_f32_from_bf16_side("model.llm.embed_norm.weight", "embed_tokens.embed_norm.weight", {D})) return false;
    if (!add_f32_from_bf16_side("model.llm.norm.weight", "norm.weight", {D})) return false;
    if (!add_f32_side_mat("model.llm.attn_res.output_query", "final_input.query", {D})) return false;

    // Loop cross-pass queries: message_input.query [12, 4, 2304] f32; row order per the
    // GGUF loader: row0=q[2i], row1=kv[2i], row2=kv[2i+1], row3=q[2i+1].
    {
        std::vector<float> mq;
        std::vector<int64_t> sh;
        if (!decode_side_entry("message_input.query", mq, sh, err)) return false;
        if (sh.size() != 3 || sh[0] != 12 || sh[1] != 4 || sh[2] != D) {
            err = "FV51: unexpected message_input.query shape";
            return false;
        }
        std::vector<float> hq(static_cast<size_t>(24) * D, 0.0f), hkv(static_cast<size_t>(24) * D, 0.0f);
        for (int i = 0; i < 12; ++i) {
            const float* r = mq.data() + static_cast<size_t>(i) * 4 * D;
            std::memcpy(hq.data() + static_cast<size_t>(2 * i) * D, r, D * 4);
            std::memcpy(hkv.data() + static_cast<size_t>(2 * i) * D, r + D, D * 4);
            std::memcpy(hkv.data() + static_cast<size_t>(2 * i + 1) * D, r + 2 * D, D * 4);
            std::memcpy(hq.data() + static_cast<size_t>(2 * i + 1) * D, r + 3 * D, D * 4);
        }
        add_f32("model.llm.middle_cycle_cross_pass_queries", hq, {24, D});
        add_f32("model.llm.middle_cycle_cross_pass_kv_queries", hkv, {24, D});
    }

    // Router bias: bias/e_score_correction_bias is f32 [24, 128], one row per layer.
    {
        const auto& ent = directory->entry("bias", "e_score_correction_bias");
        if (ent.dtype != "<f4" || ent.range.size != 24 * 128 * 4) {
            err = "FV51: unexpected router bias layout";
            return false;
        }
        bias_rows.resize(24 * 128);
        std::memcpy(bias_rows.data(), weights.base + ent.range.offset, bias_rows.size() * 4);
    }

    // Un-rotate a decoded attention matrix into canonical space: canon = stored @ M^T,
    // the same convention the expert bodies use. M comes from the rotations sidecar
    // (side 'a': shared q/k/v/o_gate/rpb at K=2304; side 'o': o_proj at K=3072).
    const char* parallel_trunk = std::getenv("STRATA_INK_FV51_PARALLEL_TRUNK");
    const bool parallel_attention = parallel_trunk && std::strcmp(parallel_trunk, "1") == 0;
    std::vector<float> attention_mt;
    int rotation_layer = -1;
    char rotation_side = 0;
    auto unrotate_attn = [&](int il, std::vector<float>& mat, int R, int K, char side) {
        if (rotation_layer != il || rotation_side != side) {
            const auto it = rot_index.find({il, side});
            if (it == rot_index.end() || it->second.first != K) {
                err = "FV51: missing attention rotation '" + std::string(1, side) + "' for layer " + std::to_string(il);
                return false;
            }
            const auto* rotation = reinterpret_cast<const uint16_t*>(rot_blob.data() + it->second.second);
            attention_mt.resize(static_cast<size_t>(K) * K);
            for (int r = 0; r < K; ++r)
                for (int c = 0; c < K; ++c)
                    attention_mt[static_cast<size_t>(c) * K + r] =
                        transcode::fp16_bits_to_f32(rotation[static_cast<size_t>(r) * K + c]);
            rotation_layer = il;
            rotation_side = side;
        }
        std::vector<float> canon(static_cast<size_t>(R) * K);
        unrotate_into(mat.data(), canon.data(), R, K, attention_mt.data(), parallel_attention);
        mat.swap(canon);
        return true;
    };
    AttentionCache attention_cache(weights_path, rotations);
    auto add_attention = [&](int il, const std::string& name, const std::string& section, int rows, int cols, char side) {
        const size_t elements = static_cast<size_t>(rows) * cols;
        const size_t bytes = elements * sizeof(uint16_t);
        const size_t off = align64(sec1.size());
        sec1.resize(off + bytes, 0);
        auto* dst = sec1.data() + off;
        if (!attention_cache.read(dst, bytes)) {
            std::vector<float> mat;
            if (!decode_nf4_attention(section, mat, err)) return false;
            if (mat.size() != elements) {
                err = "FV51: unexpected attention shape for " + section;
                return false;
            }
            if (!unrotate_attn(il, mat, rows, cols, side)) return false;
            auto* bf16 = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < elements; ++i) bf16[i] = f32_to_bf16(mat[i]);
            attention_cache.write(dst, bytes);
        }
        TInfo ti;
        ti.name = name;
        ti.fmt = F_BF16;
        ti.shape = {rows, cols};
        ti.off = off;
        ti.bytes = bytes;
        m.trunk[name] = std::move(ti);
        return true;
    };

    // ---- per-layer tensors ---------------------------------------------------
    for (int il = 0; il < kNPhys; ++il) {
        const std::string lp = "layers." + std::to_string(il) + ".";
        const std::string asec = "L" + std::to_string(il) + ".";
        const std::string p = "model.llm.layers." + std::to_string(il) + ".";
        const bool is_swa = (m.c.is_swa[il] != 0);

        if (!add_attention(il, p + "attn.wq_du.weight", asec + "self_attn.q_proj.linear", 3072, D, 'a') ||
            !add_attention(il, p + "attn.wk_dv.weight", asec + "self_attn.k_proj.linear", 1024, D, 'a') ||
            !add_attention(il, p + "attn.wv_dv.weight", asec + "self_attn.v_proj.linear", 1024, D, 'a') ||
            !add_attention(il, p + "attn.wr_du.weight", asec + "self_attn.relative_position_bias.linear", 24 * 16, D, 'a') ||
            !add_attention(il, p + "attn.gate_attn.weight", asec + "self_attn.o_proj.gate_proj", 3072, D, 'a') ||
            !add_attention(il, p + "attn.wo_ud.weight", asec + "self_attn.o_proj.linear", D, 3072, 'o')) return false;

        if (!add_bf16_mat_raw(p + "attn.attn_sink_proj.weight", lp + "self_attn.sink_proj.weight", 24, D)) return false;
        if (!add_f32_side_mat(p + "mlp.gate.weight", lp + "mlp.gate.weight", {128, D})) return false;
        add_f32(p + "mlp.gate.bias",
                std::vector<float>(bias_rows.begin() + il * 128, bias_rows.begin() + (il + 1) * 128), {128});
        if (!add_f32_from_bf16_side(p + "mlp_norm.weight", lp + "post_attention_layernorm.weight", {D})) return false;

        if (is_swa) {
            if (!add_f32_from_bf16_side(p + "attn_norm.weight", lp + "input_layernorm.weight", {D})) return false;
        } else {
            if (!add_f32_from_bf16_side(p + "q_input_norm.weight", lp + "q_input_layernorm.weight", {D})) return false;
            if (!add_f32_from_bf16_side(p + "k_input_norm.weight", lp + "k_input_layernorm.weight", {D})) return false;
            if (!add_f32_from_bf16_side(p + "v_input_norm.weight", lp + "v_input_layernorm.weight", {D})) return false;
        }

        if (!add_f32_from_bf16_side(p + "attn.q_l2_clip.scale", lp + "self_attn.q_proj.norm.scale", {24, 128})) return false;
        if (!add_f32_from_bf16_side(p + "attn.rel_l2_clip.scale", lp + "self_attn.relative_position_bias.norm.scale", {24, 16})) return false;
        if (!add_f32_from_bf16_side(p + "attn.rel_logits_proj.proj", lp + "self_attn.relative_position_bias.proj", {16, 1024})) return false;

        // ShortConv weights: [C, 1, 4] f32 native -> [C, 4].
        if (!add_f32_side_mat(p + "attn_sconv.weight", lp + "post_attention_convolution.conv1d.weight", {D, 4})) return false;
        if (!add_f32_side_mat(p + "mlp_sconv.weight", lp + "post_mlp_convolution.conv1d.weight", {D, 4})) return false;
        if (is_swa) {
            if (!add_f32_side_mat(p + "attn.k_sconv.weight", lp + "self_attn.k_proj.sconv.conv1d.weight", {1024, 4})) return false;
            if (!add_f32_side_mat(p + "attn.v_sconv.weight", lp + "self_attn.v_proj.sconv.conv1d.weight", {1024, 4})) return false;
        } else {
            if (!add_f32_from_bf16_side(p + "attn.k_sconv.static_w", lp + "self_attn.k_proj.sconv.static_weight", {4, 1024})) return false;
            if (!add_f32_from_bf16_side(p + "attn.v_sconv.static_w", lp + "self_attn.v_proj.sconv.static_weight", {4, 1024})) return false;
            if (!add_bf16_mat_raw(p + "attn.k_sconv.weight_proj", lp + "self_attn.k_proj.sconv.weight_proj.weight", 32, D)) return false;
            if (!add_bf16_mat_raw(p + "attn.v_sconv.weight_proj", lp + "self_attn.v_proj.sconv.weight_proj.weight", 32, D)) return false;
        }

        if (il > 0) {
            const int nq = is_swa ? 1 : 3;
            if (!add_f32_side_mat("model.llm.attn_res.attn_queries." + std::to_string(il - 1),
                                  lp + "attention_input.query", {nq, D}))
                return false;
        }
        if (!add_f32_side_mat("model.llm.attn_res.mlp_queries." + std::to_string(il),
                              lp + "mlp_input.query", {D}))
            return false;

        // Loop controllers (message gates) on the core layers 6..17.
        if (il >= kCoreStart && il < kCoreEnd) {
            static const char* mods[4] = {"attn", "k", "v", "mlp"};
            static const char* src[4] = {"q", "k", "v", "mlp"};
            for (int mi = 0; mi < 4; ++mi) {
                const std::string g = lp + std::string(src[mi]) + "_message_gate.";
                if (!add_f32_side_mat(p + "controllers." + mods[mi] + ".down_weight", g + "down_proj.weight", {64, 2 * D})) return false;
                if (!add_f32_side_mat(p + "controllers." + mods[mi] + ".gain_weight", g + "message_gate_proj.weight", {D, 64})) return false;
                if (!add_f32_side_mat(p + "controllers." + mods[mi] + ".forget_weight", g + "forget_gate_proj.weight", {D, 64})) return false;
            }
        }
    }
    attention_cache.commit();
    return true;
}

void Fv51Adapter::Impl::build_expert_dir(std::vector<int>& dir_index_of, std::vector<uint16_t>& vram_load_order) {
    dir_index_of.assign(static_cast<size_t>(kNPhys) * kNExperts, -1);
    uint32_t virt = 0;
    for (int il = 0; il < kNPhys; ++il) {
        for (int e = 0; e < kNExperts; ++e) {
            strata::artifact::StrataExpertEntry ent {};
            ent.expert_id = static_cast<uint16_t>(e);
            ent.gu_code_id = sk_code;
            ent.dn_code_id = sk_code;
            uint32_t dn_off = 0, body_bytes = 0;
            transcode::transcoded_sk_expert_layout(
                static_cast<strata::quant::sk::SkCode>(sk_code),
                static_cast<strata::quant::sk::SkCode>(sk_code),
                kHidden, kInter, dn_off, body_bytes);
            ent.dn_offset = dn_off;
            ent.body_bytes = body_bytes;
            ent.body_offset = virt;
            virt += body_bytes;
            const int idx = static_cast<int>(expert_dir->size());
            expert_dir->push_back(ent);
            dir_index_of[static_cast<size_t>(il) * kNExperts + e] = idx;
        }
    }
    vram_load_order.clear();
    vram_load_order.reserve(static_cast<size_t>(kNPhys) * kNExperts);
    for (int il = kCoreStart; il < kCoreEnd; ++il)
        for (int e = 0; e < kNExperts; ++e)
            vram_load_order.push_back(static_cast<uint16_t>(il * kNExperts + e));
    for (int il = 0; il < kCoreStart; ++il)
        for (int e = 0; e < kNExperts; ++e)
            vram_load_order.push_back(static_cast<uint16_t>(il * kNExperts + e));
    for (int il = kCoreEnd; il < kNPhys; ++il)
        for (int e = 0; e < kNExperts; ++e)
            vram_load_order.push_back(static_cast<uint16_t>(il * kNExperts + e));
    if (const char* path = std::getenv("STRATA_INK_FV51_EXPERT_ORDER")) {
        // Optional routing profile: whitespace-separated keys, hottest first.
        // Unlisted experts retain their normal relative order.
        std::ifstream profile(path);
        std::vector<uint16_t> ordered;
        ordered.reserve(vram_load_order.size());
        std::vector<bool> seen(vram_load_order.size(), false);
        for (std::string value; profile >> value;) {
            char* end = nullptr;
            const long key = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end || key < 0 ||
                static_cast<size_t>(key) >= seen.size() || seen[key]) {
                std::fprintf(stderr, "[FV51] ignoring invalid expert order: %s\n", path);
                return;
            }
            seen[key] = true;
            ordered.push_back(static_cast<uint16_t>(key));
        }
        if (!profile.eof() || ordered.empty()) {
            std::fprintf(stderr, "[FV51] ignoring unreadable or empty expert order: %s\n", path);
            return;
        }
        std::fprintf(stderr, "[FV51] expert order from profile: %zu experts\n", ordered.size());
        for (uint16_t key : vram_load_order)
            if (!seen[key]) ordered.push_back(key);
        vram_load_order.swap(ordered);
    }
}

// ---------------------------------------------------------------------------

void Fv51Adapter::Impl::ensure_layer(int il, std::string& err) const {
    if (cache_layer == il) return;
    if (il < 0 || il >= kNPhys) {
        err = "FV51: physical layer out of range";
        return;
    }
    err.clear();

    // Transposed rotations for this layer (f32), used by every expert's unrotation.
    // MT[k*K + c] = M[c*K + k]; the sidecar stores M row-major as fp16.
    auto build_mt = [&](const char side, int K, std::vector<float>& mt) {
        const auto it = rot_index.find({il, side});
        if (it == rot_index.end() || it->second.first != K) {
            throw std::runtime_error("FV51: missing rotation for layer " + std::to_string(il));
        }
        const uint16_t* m = reinterpret_cast<const uint16_t*>(rot_blob.data() + it->second.second);
        mt.assign(static_cast<size_t>(K) * K, 0.0f);
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < K; ++c) {
                mt[static_cast<size_t>(c) * K + r] = transcode::fp16_bits_to_f32(m[static_cast<size_t>(r) * K + c]);
            }
        }
    };
    // Disk cache: the decoded S_K bodies live in a folder beside the weights, so a
    // second run skips the CPU trellis pass entirely. STRATA_INK_FV51_CACHE=0 turns
    // it off; deleting the folder (or changing STRATA_INK_FV51_SK_CODE / the weights)
    // invalidates it through the header check below.
    uint32_t body_bytes = 0, dn_off = 0;
    bool cache_on = true;
    if (const char* ce = std::getenv("STRATA_INK_FV51_CACHE")) cache_on = ce[0] != '0';
    std::filesystem::path cache_file;
    if (cache_on) {
        try {
            transcode::transcoded_sk_expert_layout(
                static_cast<strata::quant::sk::SkCode>(sk_code),
                static_cast<strata::quant::sk::SkCode>(sk_code),
                kHidden, kInter, dn_off, body_bytes);
            cache_file = expert_cache_path(weights_path, il, sk_code);
            std::filesystem::create_directories(cache_file.parent_path());
        } catch (...) {
            cache_on = false;
        }
    }
    if (cache_on && std::filesystem::exists(cache_file)) {
        // Header (40 B): magic "STRATAFV51XC\x01" at 0, u32 layer at 16, u32 sk_code at
        // 20, u32 body_bytes at 24, u64 weights size at 32; then kNExperts bodies.
        std::ifstream cf(cache_file, std::ios::binary | std::ios::ate);
        const auto csize = cf.tellg();
        if (csize >= static_cast<std::streamoff>(kExpertCacheHeader)) {
            cf.seekg(0);
            uint8_t hdr[kExpertCacheHeader] = {};
            if (cf.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) &&
                valid_expert_cache(hdr, static_cast<uint64_t>(csize), il, sk_code, body_bytes, weights.size)) {
                cache_bodies.assign(kNExperts, std::vector<uint8_t>());
                for (int e = 0; e < kNExperts; ++e) {
                    cache_bodies[static_cast<size_t>(e)].resize(body_bytes);
                    cf.read(reinterpret_cast<char*>(cache_bodies[static_cast<size_t>(e)].data()),
                            static_cast<std::streamsize>(body_bytes));
                }
                if (cf) {
                    cache_layer = il;
                    std::fprintf(stderr, "FV51DBG: layer %d cache hit\n", il);
                    return;
                }
            }
        }
    }

    std::fprintf(stderr, "FV51DBG: ensure_layer %d start\n", il);
    try {
        build_mt('g', kHidden, mt_gu);
        build_mt('d', kInter, mt_dn);
    } catch (const std::exception& ex) {
        err = ex.what();
        return;
    }
    cache_bodies.assign(kNExperts, std::vector<uint8_t>());
    std::atomic<int> next {0};
    std::atomic<bool> failed {false};
    std::mutex err_mu;
    std::string par_err;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_thr = std::max(1u, std::min(16u, hw > 1 ? hw - 1 : 1u));
    const uint8_t* wbase = weights.base;
    const uint64_t wsize = weights.size;
    const fv51::Directory* dir = directory.get();
    const std::vector<float>* cb = &codebook;
    const uint8_t code = sk_code;
    std::vector<std::thread> workers;
    workers.reserve(n_thr);
    for (unsigned t = 0; t < n_thr; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                const int e = next.fetch_add(1);
                if (e >= kNExperts || failed.load(std::memory_order_relaxed)) break;
                try {
                    std::vector<uint8_t> body;
                    decode_expert_body_impl(il, e, body, wbase, wsize, dir, cb, code, mt_gu, mt_dn);
                    cache_bodies[e] = std::move(body);
                    if (e % 16 == 0) std::fprintf(stderr, "FV51DBG: layer %d expert %d done\n", il, e);
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (par_err.empty()) par_err = ex.what();
                    failed.store(true);
                    break;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load()) {
        err = par_err.empty() ? "FV51: expert decode failed" : par_err;
        cache_layer = -1;
        return;
    }
    cache_layer = il;

    // Write the cache once per layer, after every expert decoded. A crash mid-write
    // leaves a short .part file the next run ignores (the size check fails).
    if (cache_on && body_bytes) {
        try {
            auto tmp = cache_file;
            tmp += ".part";
            {
                std::ofstream of(tmp, std::ios::binary | std::ios::trunc);
                char hdr[40] = {};
                std::memcpy(hdr, "STRATAFV51XC", 12);
                hdr[12] = 2;
                const uint32_t c_il = static_cast<uint32_t>(il), c_sk = sk_code, c_bb = body_bytes;
                const uint64_t c_ws = weights.size;
                std::memcpy(hdr + 16, &c_il, 4);
                std::memcpy(hdr + 20, &c_sk, 4);
                std::memcpy(hdr + 24, &c_bb, 4);
                std::memcpy(hdr + 32, &c_ws, 8);
                of.write(hdr, 40);
                for (int e = 0; e < kNExperts; ++e) {
                    of.write(reinterpret_cast<const char*>(cache_bodies[static_cast<size_t>(e)].data()),
                             static_cast<std::streamsize>(body_bytes));
                }
            }
            std::error_code rec;
            std::filesystem::remove(cache_file, rec);
            std::filesystem::rename(tmp, cache_file, rec);
            if (rec) std::fprintf(stderr, "FV51DBG: layer %d cache write failed: %s\n", il, rec.message().c_str());
            else std::fprintf(stderr, "FV51DBG: layer %d cached\n", il);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "FV51DBG: layer %d cache write skipped: %s\n", il, ex.what());
        }
    }
}

bool Fv51Adapter::Impl::decode_expert_body_impl(int il, int e, std::vector<uint8_t>& body,
                                                const uint8_t* wbase, uint64_t wsize,
                                                const fv51::Directory* dir, const std::vector<float>* cb,
                                                uint8_t code, const std::vector<float>& mt_gu,
                                                const std::vector<float>& mt_dn) const {
    using SkCode = strata::quant::sk::SkCode;
    const auto sk = static_cast<SkCode>(code);
    const size_t sb = strata::quant::sk::superblock_bytes(sk);
    const std::span<const uint8_t> mapped(wbase, wsize);

    const auto ent_gu = dir->expert(mapped, static_cast<unsigned>(il), true, static_cast<unsigned>(e));
    const auto ent_dn = dir->expert(mapped, static_cast<unsigned>(il), false, static_cast<unsigned>(e));

    uint32_t dn_off = 0, body_bytes = 0;
    transcode::transcoded_sk_expert_layout(sk, sk, kHidden, kInter, dn_off, body_bytes);
    body.assign(body_bytes, 0);

    // Unit SmoothQuant header: inter fp16 ones.
    uint16_t* sq = reinterpret_cast<uint16_t*>(body.data());
    for (int j = 0; j < kInter; ++j) sq[j] = 0x3C00u;

    // ---- gate/up: [2304, 2304] rotated -> unrotated -> interleaved S_K w13 ----
    {
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 gu resolved rate=%d\n", il, ent_gu.rate);
        const uint64_t tiles_per_expert = static_cast<uint64_t>(ent_gu.rows) * (ent_gu.columns / fv51::columns_per_tile);
        std::vector<float> wrot(static_cast<size_t>(ent_gu.rows) * ent_gu.columns);
        std::vector<float> alpha(ent_gu.rows);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(wbase + ent_gu.scales_f16.offset);
        for (uint32_t r = 0; r < ent_gu.rows; ++r) alpha[r] = transcode::fp16_bits_to_f32(a16[r]);
        trellis_decode(wbase + ent_gu.packed.offset, tiles_per_expert, ent_gu.rows, ent_gu.columns,
                       alpha.data(), cb->data(), wrot.data(), ent_gu.rate);
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 gu trellis done\n", il);
        std::vector<float> canon(wrot.size());
        unrotate_into(wrot.data(), canon.data(), static_cast<int>(ent_gu.rows), kHidden, mt_gu.data());
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 gu unrotate done\n", il);
        const size_t row_out_b = (kHidden / 256) * sb;
        uint8_t* w13 = body.data() + 2 * kInter;
        for (int j = 0; j < kInter; ++j) {
            encode_row_sk(canon.data() + static_cast<size_t>(j) * kHidden, kHidden, code,
                          w13 + static_cast<size_t>(2 * j) * row_out_b);
            encode_row_sk(canon.data() + static_cast<size_t>(kInter + j) * kHidden, kHidden, code,
                          w13 + static_cast<size_t>(2 * j + 1) * row_out_b);
        }
    }

    // ---- down: [2304, 1152] rotated -> unrotated -> paired 2-row S_K w2 ----
    {
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 dn start rate=%d\n", il, ent_dn.rate);
        const uint64_t tiles_per_expert = static_cast<uint64_t>(ent_dn.rows) * (ent_dn.columns / fv51::columns_per_tile);
        std::vector<float> wrot(static_cast<size_t>(ent_dn.rows) * ent_dn.columns);
        std::vector<float> alpha(ent_dn.rows);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(wbase + ent_dn.scales_f16.offset);
        for (uint32_t r = 0; r < ent_dn.rows; ++r) alpha[r] = transcode::fp16_bits_to_f32(a16[r]);
        trellis_decode(wbase + ent_dn.packed.offset, tiles_per_expert, ent_dn.rows, ent_dn.columns,
                       alpha.data(), cb->data(), wrot.data(), ent_dn.rate);
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 dn trellis done\n", il);
        std::vector<float> canon(wrot.size());
        unrotate_into(wrot.data(), canon.data(), static_cast<int>(ent_dn.rows), kInter, mt_dn.data());
        if (e == 0) std::fprintf(stderr, "FV51DBG: L%d e0 dn unrotate done\n", il);
        const size_t pair_out_b = ((2 * kInter) / 256) * sb;
        uint8_t* w2 = body.data() + dn_off;
        std::vector<float> pair(2 * kInter);
        for (int p = 0; p < kHidden / 2; ++p) {
            std::memcpy(pair.data(), canon.data() + static_cast<size_t>(2 * p) * kInter, kInter * 4);
            std::memcpy(pair.data() + kInter, canon.data() + static_cast<size_t>(2 * p + 1) * kInter, kInter * 4);
            encode_row_sk(pair.data(), 2 * kInter, code, w2 + static_cast<size_t>(p) * pair_out_b);
        }
    }
    return true;
}

}  // namespace ink2
