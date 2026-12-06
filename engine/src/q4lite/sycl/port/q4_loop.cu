// src/q4lite/q4_loop.cu - see q4_loop.hpp (Dual-Coda Recurrent Loop Adapter, Gate G7).
#include "q4_loop.hpp"

#include "q4_glue.hpp"
#include "ling32_kernels.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

void LoopAdapter::release() {
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
    }
    arena_bytes_ = 0;
    active_coda_.clear();
    std::memset(mixer, 0, sizeof mixer);
    std::memset(core_pass, 0, sizeof core_pass);
    std::memset(coda, 0, sizeof coda);
    std::memset(cd_omega, 0, sizeof cd_omega);
}

bool LoopAdapter::load(const std::string& path, const std::string& model_tier, const std::string& coda_mode, int device, std::string& err) {
    release();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop adapter: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    if (file_size < 16) { err = "loop adapter: file too small"; return false; }

    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || 8 + hdr_len > file_size || hdr_len > (64ull << 20)) {
        err = "loop adapter: invalid safetensors header length";
        return false;
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) { err = "loop adapter: short read of safetensors header"; return false; }
    const uint64_t data_base = 8 + hdr_len;

    std::map<std::string, StEntry> T;
    try {
        const auto root = strata::ling32::json::json_parse(hdr_str);
        for (const auto& kv : root.o) {
            if (kv.first == "__metadata__") continue;
            const auto& v = kv.second;
            StEntry e;
            e.dtype = v.at("dtype").str();
            const auto& sh = v.at("shape");
            for (size_t i = 0; i < sh.size(); ++i) e.shape.push_back(sh[i].i());
            const auto& off = v.at("data_offsets");
            e.begin = static_cast<uint64_t>(off[0].i());
            e.end   = static_cast<uint64_t>(off[1].i());
            if (e.end < e.begin || data_base + e.end > file_size) {
                err = "loop adapter: tensor offset out of bounds: " + kv.first;
                return false;
            }
            T[kv.first] = std::move(e);
        }
    } catch (const std::exception& ex) {
        err = std::string("loop adapter header: ") + ex.what();
        return false;
    }

    const std::string cm = lower_str(coda_mode);
    const std::string tier_lc = lower_str(model_tier);
    if (cm.empty() || cm == "auto") {
        active_coda_ = (tier_lc.find("compact") != std::string::npos) ? "compact" : "universal";
    } else if (cm == "compact" || cm == "universal") {
        active_coda_ = cm;
    } else {
        err = "loop adapter: unknown coda mode '" + coda_mode + "' (expected auto, compact, or universal)";
        return false;
    }

    // Read meta.cd_omega [12]
    {
        auto it = T.find("meta.cd_omega");
        if (it == T.end() || (it->second.end - it->second.begin) != 12 * 2) {
            err = "loop adapter: missing or invalid meta.cd_omega";
            return false;
        }
        uint16_t raw[12];
        f.seekg(static_cast<std::streamoff>(data_base + it->second.begin));
        f.read(reinterpret_cast<char*>(raw), sizeof raw);
        for (int i = 0; i < 12; ++i) {
            const float w = bf16_to_f32(raw[i]);
            cd_omega[i] = std::max(0.0f, std::min(1.0f, w));
        }
    }

    // Plan flat float32 arena (64-float aligned per tensor)
    struct Req {
        std::string name;
        int64_t numel;
        const float** slot;
        size_t f_off;
    };
    std::vector<Req> reqs;
    size_t total_floats = 0;
    auto plan = [&](const std::string& name, int64_t numel, const float** slot) {
        total_floats = (total_floats + 63) & ~size_t(63);
        reqs.push_back(Req{name, numel, slot, total_floats});
        total_floats += static_cast<size_t>(numel);
    };

    constexpr int64_t D = 2048, HD = 8192;
    for (int il = kCoreStart; il < kCoreEnd; ++il) {
        const int idx = il - kCoreStart;
        const std::string p = "mixers." + std::to_string(il) + ".";
        plan(p + "norm.weight",  HD,             &mixer[idx].norm);
        plan(p + "mix_a.weight", kRankMix * HD,  &mixer[idx].mix_a);
        plan(p + "mix_b.weight", HD * kRankMix,  &mixer[idx].mix_b);
        plan(p + "gate.weight",  HD,             &mixer[idx].gate);
    }
    for (int p_idx = 1; p_idx <= 2; ++p_idx) {
        for (int il = kCoreStart; il < kCoreEnd; ++il) {
            LoopLoraPair& lp = core_pass[p_idx - 1][il - kCoreStart];
            const std::string p = "core_lora.pass_" + std::to_string(p_idx) + "." + std::to_string(il) + ".";
            plan(p + "attn_a.weight", kRankLora * D, &lp.attn_a);
            plan(p + "attn_b.weight", D * kRankLora, &lp.attn_b);
            plan(p + "mlp_a.weight",  kRankLora * D, &lp.mlp_a);
            plan(p + "mlp_b.weight",  D * kRankLora, &lp.mlp_b);
        }
    }
    for (int il = kCodaStart; il < kCodaEnd; ++il) {
        LoopLoraPair& lp = coda[il - kCodaStart];
        const std::string p = "coda_lora." + active_coda_ + "." + std::to_string(il) + ".";
        plan(p + "attn_a.weight", kRankLora * D, &lp.attn_a);
        plan(p + "attn_b.weight", D * kRankLora, &lp.attn_b);
        plan(p + "mlp_a.weight",  kRankLora * D, &lp.mlp_a);
        plan(p + "mlp_b.weight",  D * kRankLora, &lp.mlp_b);
    }

    std::vector<float> host_arena(total_floats, 0.0f);
    std::vector<uint16_t> bf_tmp;
    for (const Req& r : reqs) {
        auto it = T.find(r.name);
        if (it == T.end()) { err = "loop adapter: missing tensor " + r.name; return false; }
        int64_t ne = 1;
        for (int64_t d : it->second.shape) ne *= d;
        if (ne != r.numel) {
            err = "loop adapter: shape mismatch on " + r.name + " (got " + std::to_string(ne) + ", expected " + std::to_string(r.numel) + ")";
            return false;
        }
        const uint64_t nb = it->second.end - it->second.begin;
        f.seekg(static_cast<std::streamoff>(data_base + it->second.begin));
        float* dst = host_arena.data() + r.f_off;
        if (it->second.dtype == "BF16") {
            if (nb != static_cast<uint64_t>(r.numel) * 2) { err = "loop adapter: byte size mismatch on " + r.name; return false; }
            bf_tmp.resize(static_cast<size_t>(r.numel));
            f.read(reinterpret_cast<char*>(bf_tmp.data()), static_cast<std::streamsize>(nb));
            for (int64_t i = 0; i < r.numel; ++i) dst[i] = bf16_to_f32(bf_tmp[static_cast<size_t>(i)]);
        } else if (it->second.dtype == "F32") {
            if (nb != static_cast<uint64_t>(r.numel) * 4) { err = "loop adapter: byte size mismatch on " + r.name; return false; }
            f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nb));
        } else {
            err = "loop adapter: unsupported dtype " + it->second.dtype + " on " + r.name;
            return false;
        }
        if (!f) { err = "loop adapter: read failed on " + r.name; return false; }
    }

    if (cudaSetDevice(device) != cudaSuccess) { err = "loop adapter: cudaSetDevice failed"; return false; }
    arena_bytes_ = total_floats * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void**>(&arena_), arena_bytes_) != cudaSuccess) {
        arena_bytes_ = 0;
        err = "loop adapter: cudaMalloc failed";
        return false;
    }
    if (cudaMemcpy(arena_, host_arena.data(), arena_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        release();
        err = "loop adapter: H2D upload failed";
        return false;
    }
    for (const Req& r : reqs) *r.slot = arena_ + r.f_off;
    return true;
}

void LoopAdapter::apply_mixer(int il, const float* r_entry, const float* r_loop_exit, int N, float eps,
                              float* r_mixed, float* scratch_hd, float* scratch_rmix, cudaStream_t s) const {
    constexpr int HD = 8192;
    const LoopMixerWeights& w = mixer[il - kCoreStart];
    gpu::loop_delta_rmsnorm(r_loop_exit, r_entry, w.norm, N, HD, eps, scratch_hd, s);
    L::gemv_f32(w.mix_a, kRankMix, HD, scratch_hd, N, scratch_rmix, s);
    gpu::loop_silu(scratch_rmix, N * kRankMix, s);
    L::gemv_f32(w.mix_b, HD, kRankMix, scratch_rmix, N, scratch_hd, s);
    gpu::loop_gate_add(r_entry, scratch_hd, w.gate, N, HD, r_mixed, s);
}

void LoopAdapter::apply_lora_attn(const LoopLoraPair& lp, const float* x, const float* d_omega, int N,
                                  float* y, float* scratch_rlora, float* scratch_dy, cudaStream_t s) const {
    constexpr int D = 2048;
    L::gemv_f32(lp.attn_a, kRankLora, D, x, N, scratch_rlora, s);
    L::gemv_f32(lp.attn_b, D, kRankLora, scratch_rlora, N, scratch_dy, s);
    gpu::loop_scale_add(y, scratch_dy, d_omega, kLoraScale, N, D, s);
}

void LoopAdapter::apply_lora_mlp(const LoopLoraPair& lp, const float* x, const float* d_omega, int N,
                                 float* y, float* scratch_rlora, float* scratch_dy, cudaStream_t s) const {
    constexpr int D = 2048;
    L::gemv_f32(lp.mlp_a, kRankLora, D, x, N, scratch_rlora, s);
    L::gemv_f32(lp.mlp_b, D, kRankLora, scratch_rlora, N, scratch_dy, s);
    gpu::loop_scale_add(y, scratch_dy, d_omega, kLoraScale, N, D, s);
}

}  // namespace strata::q4lite
