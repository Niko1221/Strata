// hy4-flash model loading, inference and verification benchmarks.
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/serve_execution.hpp"
#include "strata/hy4flash_gguf/engram_io.hpp"
#include "strata/hy4flash_gguf/host_memory.hpp"
#include "strata/hy4flash_gguf/engine.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/dfly_cond_graph.hpp"
#include "strata/hy4flash_gguf/dfly_loop.hpp"
#include "strata/hy4flash_gguf/dfly_slim.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/kv_vmm_elastic.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"
#include "strata/hy4flash_gguf/overlapped_moe_v2.hpp"
#include "strata/hy4flash_gguf/prefill_moe.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/ampere_sm86_moe_v2.hpp"
#include "strata/hy4flash_gguf/ada_fp8_prefill.hpp"
#include "strata/hy4flash_gguf/vhead_bitplane.hpp"
#include "strata/hy4flash_gguf/slab_tierpool_v2.hpp"
#include "strata/hy4flash_gguf/fused_moe_legacy_v2.hpp"
#include "strata/hy4flash_gguf/indexer_hmma_legacy.hpp"
#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"
#include "strata/hy4flash_gguf/pascal_sm61_decode_mla.hpp"
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"
#include "strata/hy4flash_gguf/layer_major_8k_pipe.hpp"
#include "strata/hy4flash_gguf/selective_dense_pp.hpp"
#endif
#include "strata/hy4flash_gguf/sampler.hpp"
#if defined(STRATA_HY4_FLASH_GPU_SAMPLER) && STRATA_HY4_FLASH_GPU_SAMPLER
#include "strata/hy4flash_gguf/gpu_sampler.hpp"
#endif
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/session_3tier.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/cpu/expert_layout.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "strata/hy4flash_gguf/quant_advisor.hpp"
#include "strata/hy4flash_gguf/remote_peer.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/bf16_gemv_r4.cuh"
#include "own/dense_packed_hc_v2.cuh"
#include "own/sm120_v3_backend.hpp"
#include "own/device.hpp"
#include "own/host_alloc.hpp"
#include "own/mla_hmma_legacy.cuh"
#include "own/mla_indexer_v2.cuh"
#include "own/verify_dedup_v2.cuh"
#include "cpu/fused_gu_cpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// The profiler range `--verify-bench` brackets for `nsys --capture-range=cudaProfilerApi`. Declared here
// because this toolkit ships libcudart's two symbols without cuda_profiler_api.h.
extern "C" cudaError_t cudaProfilerStart(void);
extern "C" cudaError_t cudaProfilerStop(void);

namespace strata::hy4_flash {
namespace {

// Prevent CUDA 12.2+ lazy module loading from deadlocking async/window GPU doorbell waiters
// when an unloaded masked/window kernel triggers cuModuleLoadData while a spin-wait kernel is live,
// and avoid +92 ms first-verify-round CUmodule load stalls inside decode_ms (Rule-2 measured on PRO 6000).
#if !defined(_WIN32)
__attribute__((constructor))
#endif
static void ensure_eager_cuda_modules() {
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
}
#if defined(_WIN32)
static const bool kEnsureEagerCudaModulesInit = (ensure_eager_cuda_modules(), true);
#endif

const char* model_path(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--model") == 0) return argv[i + 1];
    return nullptr;
}

bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return true;
    return false;
}

const char* flag_value(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    return nullptr;
}

/// Validate packed tensor shapes before uploading model weights.
struct Loaded {
    core::WeightTable table;
    core::NativeDense dense;
    void* arena = nullptr;
    uint64_t arena_bytes = 0;
    int64_t native_served = 0;
    int64_t shape_only = 0;

    ~Loaded() {
        // The arena outlives every WeightRef that points into it, so it is freed last and only here.
        if (arena) cudaFree(arena);
    }
};

bool load_pack(const std::string& pack, const std::string& shard, const Geometry& g, Loaded& out,
               std::string& err) try {
    const std::vector<std::string> shards = gguf_split_paths(shard);

    // Exclude shape-only pack entries from the dense arena.
    std::set<std::string> skip;
    if (!core::WeightTable::index_shape_only(pack, skip, err)) return false;
    out.shape_only = (int64_t) skip.size();
    // Of those, the ones NativeDense uploads and attaches itself.
    std::set<std::string> served;
    if (!core::NativeDense::served_names(shards, /*include_ple_key=*/false, served, err)) return false;
    out.native_served = (int64_t) served.size();

    if (!core::WeightTable::pool_bytes(pack, out.arena_bytes, err, skip.empty() ? nullptr : &skip)) return false;
    if (const cudaError_t ce = cudaMalloc(&out.arena, out.arena_bytes); ce != cudaSuccess) {
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        own::mem_info(&free_b, &total_b);
        err = "cudaMalloc(" + std::to_string(out.arena_bytes) + ") for the weight arena failed (" +
              cudaGetErrorString(ce) + "): " + std::to_string(free_b >> 20) + " MiB of " +
              std::to_string(total_b >> 20) + " MiB free";
        return false;
    }
    if (!out.table.load(pack, out.arena, out.arena_bytes, err, skip.empty() ? nullptr : &skip)) return false;
    if (!out.dense.load(shards, out.table, err, /*include_ple_key=*/false, 0, g.trunk_blocks)) return false;

    // One line per expert ordinal, not per block: this model's leading block has a dense FFN and routes nothing.
    if (!cpu::expert_layout_load(pack, g.n_expert_ordinals(), g.n_experts, err,
                                          /*block_base=*/g.dense_blocks, g.expert_dim, g.expert_ff,
                                          g.swiglu_clamp, g.trunk_blocks - g.dense_blocks))
        return false;
    return true;
} catch (const std::exception& e) {
    err = std::string("loading the pack: ") + e.what();
    return false;
}

/// Validate packed tensor metadata against the GGUF descriptors.
bool verify_against_gguf(const std::string& shard, const Loaded& l, int64_t& checked, std::string& err) try {
    checked = 0;
    const core::WeightTable& t = l.table;
    for (const std::string& path : gguf_split_paths(shard)) {
        const GgufFile gguf(path);
        for (const TensorInfo& ti : gguf.tensors()) {
            const core::WeightRef* w = t.find(ti.name);
            if (w == nullptr) continue;   // experts and the Engram table are not in the arena, by design
            const int64_t ne0 = ti.shape.empty() ? 0 : (int64_t) ti.shape[0];
            const int64_t ne1 = ti.shape.size() > 1 ? (int64_t) ti.shape[1] : 0;
            const int64_t ne2 = ti.shape.size() > 2 ? (int64_t) ti.shape[2] : 0;
            if (w->ne0 != ne0 || w->ne1 != ne1 || w->ne2 != ne2) {
                err = ti.name + ": the pack says [" + std::to_string(w->ne0) + ", " + std::to_string(w->ne1) +
                      ", " + std::to_string(w->ne2) + "], the model [" + std::to_string(ne0) + ", " +
                      std::to_string(ne1) + ", " + std::to_string(ne2) + "]";
                return false;
            }
            ++checked;
        }
    }
    return true;
} catch (const std::exception& e) {
    err = std::string("verifying the pack against the model: ") + e.what();
    return false;
}

/// Report the detected architecture, geometry and model support status.
void print_status(const char* path, const std::string& guard, const std::string& shape) {
    std::printf("%s (architecture '%s')\n", model_family_title(ModelFamily::Hy4Flash),
                model_family_arch(ModelFamily::Hy4Flash));
    if (path) std::printf("  model file     %s\n", path);
    std::printf("  metadata       %s\n", guard.empty() ? "readable, every key this engine needs is present"
                                                       : guard.c_str());
    if (!shape.empty()) std::printf("%s\n", shape.c_str());
    std::printf("  expert tiers   --expert-vram <GiB> sizes the GPU expert pool.\n"
                "                 Default: preload all trunk experts into the host file cache.\n"
                "                 --resident-experts keeps the GPU complement in RAM and swaps on demand.\n");
}

bool read_budget(int argc, char** argv, const char* flag, const char* env, std::size_t& bytes) {
    const char* value = std::getenv(env);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            if (++i == argc) return false;
            value = argv[i];
        }
    }
    if (!value) return true;
    char* end = nullptr;
    errno = 0;
    const double gib = std::strtod(value, &end);
    const double size = gib * (1ULL << 30);
    if (errno == ERANGE || end == value || *end || !std::isfinite(size) || gib < 0 ||
        (gib > 0 && size < 1) || size >= (double) SIZE_MAX) return false;
    bytes = static_cast<std::size_t>(size);
    return true;
}

}  // namespace

namespace {

/// Check the drafter on a real prefix and validate the target cache after verification.
int dfly_check(int argc, char** argv, const char* draft_path, const char* path, const Geometry& g,
               const char* pack, const std::vector<int32_t>& tokens, const ForwardOptions& fo, DenseResidency& dense,
               KvCache& cache, int reserve) {
    const int64_t vocab = g.vocab_size;
    int depth = 600, k = 3, steps = 32;
    if (const char* v = flag_value(argc, argv, "--dfly-depth")) depth = std::atoi(v);
    if (const char* v = flag_value(argc, argv, "--dfly-k")) k = std::atoi(v);
    if (const char* v = flag_value(argc, argv, "--dfly-steps")) steps = std::max(0, std::atoi(v));
    const bool synthetic = has_flag(argc, argv, "--dfly-synthetic");
    DflyDrafter::BindOptions bo;
    if (const char* v = flag_value(argc, argv, "--dfly-negative-control")) {
        if (std::string(v) != "reverse-layers") {
            std::fprintf(stderr, "hy4_flash: --dfly-negative-control knows only reverse-layers\n");
            return 2;
        }
        bo.reverse_layers = true;
    }
    if (k < 1 || k > DflyDrafter::kMaxK) { std::fprintf(stderr, "hy4_flash: --dfly-k must be 1..%d\n", DflyDrafter::kMaxK); return 2; }
    const int w = k + 1;
    if (depth < 2 || depth > (int) tokens.size() || depth + steps + w + 1 > reserve) {
        std::fprintf(stderr, "hy4_flash: --dfly-check needs 2 <= depth <= %zu ids and depth + steps + %d <= %d reserved\n",
                     tokens.size(), w + 1, reserve);
        return 2;
    }
    if (kv_format(cache) == kKvF32) { std::fprintf(stderr, "hy4_flash: --dfly-check needs F16 or Q8_0 KV\n"); return 2; }
    std::string err;
    // Every sparse block's selection is kept; the context picks the drafter's five BY BLOCK ID.
    const int n_blk = (int) g.layers.size() - g.n_mtp_blocks;
    DflyCapture cap;
    cap.mode = DflyCapture::Mode::prefill_tail;
    for (int b = 0; b < n_blk; ++b)
        if (g.layers[(std::size_t) b].attention != Attention::Sliding) cap.sel_blocks.push_back(b);
    if (!cap.init(g, 1, err)) { std::fprintf(stderr, "hy4_flash: %s\n", err.c_str()); return 2; }

    // ---- prefill, the last chunk with logits and the capture
    std::vector<int32_t> history(tokens.begin(), tokens.begin() + depth);
    const int chunk = prefill_chunk_max();
    std::vector<float> lg;
    cache.len = 0;
    for (int at = 0; at < depth; at += chunk) {
        const int n = std::min(chunk, depth - at);
        const bool last = at + n == depth;
        const std::vector<int32_t> part(history.begin() + at, history.begin() + at + n);
        ForwardOptions co = fo;
        co.history = &history;
        co.want_logits = last;
        co.logits_last_only = last && n > kGemmT;
        co.dfly = last ? &cap : nullptr;
        if (!forward_prefill(path, g, pack, part, lg, err, co) || (last && !cap.valid)) {
            std::fprintf(stderr, "hy4_flash: --dfly-check prefill at %d: %s\n", at, err.c_str());
            return 2;
        }
    }
    const bool resident = dense_experts_complete(dense);
    std::printf("DF_CONF depth=%d k=%d steps=%d synthetic=%d negative_control=%s experts_resident=%d reserve=%d\n",
                depth, k, steps, synthetic ? 1 : 0, bo.reverse_layers ? "reverse-layers" : "none", resident ? 1 : 0,
                reserve);
    if (!resident && !has_flag(argc, argv, "--verify-allow-partial")) {
        std::fprintf(stderr, "hy4_flash: --dfly-check needs the expert tier COMPLETE (or --verify-allow-partial)\n");
        return 2;
    }
    Sampler greedy(SamplerConfig{});
    const std::size_t last_row = lg.size() / (std::size_t) vocab - 1;
    int32_t anchor = (int32_t) greedy.pick(lg.data() + last_row * (std::size_t) vocab, vocab, history);
    if (anchor < 0) { std::fprintf(stderr, "hy4_flash: non-finite prefill logits\n"); return 2; }

    // ---- the drafter, after the target is warm
    DflyDrafter drafter;
    if (!drafter.load(draft_path, g, err) || !drafter.bind(dense, cache, err, bo)) {
        std::fprintf(stderr, "hy4_flash: --dfly-check: %s\n", err.c_str());
        return 2;
    }
    const std::array<int, 5> L = drafter.target_layers();
    std::printf("DF_DRAFTER weights=%.1f MiB scratch=%.1f MiB layers=%d,%d,%d,%d,%d mask=%d\n",
                drafter.weight_bytes() / 1048576.0, drafter.scratch_bytes() / 1048576.0, L[0], L[1], L[2], L[3], L[4],
                drafter.mask_id());
    std::fflush(stdout);
    const auto is_drafter_block = [&](int b) { return std::find(L.begin(), L.end(), b) != L.end(); };

    // Raw KV bytes of rows [lo, hi) of one block.
    const auto kv_rows = [&](int b, int lo, int hi, std::vector<unsigned char>& v) {
        for (int part = 0; part < 2; ++part) {
            const auto row_bytes = part == 0 ? kv_cache_lat_row_bytes(cache.kv_lora, kv_format(cache))
                                             : kv_cache_pe_row_bytes(cache.n_rot, kv_format(cache));
            const std::size_t bytes = (std::size_t) (hi - lo) * row_bytes, at = v.size();
            v.resize(at + bytes);
            const unsigned char* base = (const unsigned char*) (part == 0 ? cache.kv_cmpr[(std::size_t) b]
                                                                         : cache.k_pe[(std::size_t) b]);
            if (bytes && cudaMemcpy(v.data() + at, base + (std::size_t) lo * row_bytes, bytes, cudaMemcpyDeviceToHost) !=
                             cudaSuccess)
                return false;
        }
        return true;
    };
    struct Snap { std::vector<unsigned char> prefix, others, mine, idx; int len = 0; };
    const auto snap = [&](int a, Snap& s) {
        s = Snap{};
        s.len = cache.len;
        for (int b = 0; b < n_blk; ++b) {
            if (!kv_rows(b, 0, a, s.prefix)) return false;
            if (!kv_rows(b, a, a + w, is_drafter_block(b) ? s.mine : s.others)) return false;
        }
        std::string e;
        return dfly_indexer_snapshot(dense, s.idx, e);
    };

    long fails = 0, checks = 0;
    const auto gate = [&](bool ok, const char* what, int step) {
        ++checks;
        if (!ok) { ++fails; std::printf("DF_FAIL %s step=%d\n", what, step); }
    };
    // One checked proposal at position a from `ctx`; `again` repeats it and compares.
    const auto checked = [&](int step, int32_t anc, int a, const DflyContext& ctx, std::vector<int32_t>& out,
                             bool again) -> bool {
        out.assign((std::size_t) k, -1);   // a fallback round counts as no match
        Snap pre, post;
        if (!snap(a, pre)) { std::fprintf(stderr, "hy4_flash: snapshot failed\n"); return false; }
        std::vector<int32_t> d((std::size_t) k, -1);
        std::vector<float> c((std::size_t) k, -1.f);
        const auto t0 = std::chrono::steady_clock::now();
        const DflyResult r = drafter.propose(anc, a, ctx, k, d.data(), c.data(), err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r != DflyResult::ok) {
            std::printf("DF_FAIL propose=%s step=%d: %s\n", dfly_result_name(r), step, err.c_str());
            ++fails; ++checks;
            return r == DflyResult::safe_fallback;   // the others leave nothing to compare
        }
        drafter.drop_pending();
        bool in_vocab = true, conf_ok = true;
        for (int j = 0; j < k; ++j) {
            in_vocab = in_vocab && d[(std::size_t) j] >= 0 && d[(std::size_t) j] < vocab;
            conf_ok = conf_ok && std::isfinite(c[(std::size_t) j]) && c[(std::size_t) j] >= 0.f && c[(std::size_t) j] <= 1.f;
        }
        if (!snap(a, post)) { std::fprintf(stderr, "hy4_flash: snapshot failed\n"); return false; }
        gate(in_vocab, "ids_in_vocab", step);
        gate(conf_ok, "confidence_finite_0_1", step);
        gate(post.prefix == pre.prefix, "kv_prefix_unchanged", step);
        gate(post.others == pre.others, "kv_window_other_blocks_unchanged", step);
        gate(post.mine != pre.mine, "kv_window_drafter_blocks_written", step);
        gate(post.idx == pre.idx, "indexer_unchanged", step);
        gate(post.len == pre.len && post.len == a, "cache_len_unchanged", step);
        std::printf("DF_STEP step=%d a=%d engaged=%d result=ok ms=%.2f draft=", step, a, ctx.engaged ? 1 : 0, ms);
        for (int j = 0; j < k; ++j) std::printf("%s%d", j ? "," : "", d[(std::size_t) j]);
        std::printf(" conf=");
        for (int j = 0; j < k; ++j) std::printf("%s%.4f", j ? "," : "", c[(std::size_t) j]);
        std::printf("\n");
        if (again) {
            std::vector<int32_t> d2((std::size_t) k, -1);
            std::vector<float> c2((std::size_t) k, -1.f);
            const DflyResult r2 = drafter.propose(anc, a, ctx, k, d2.data(), c2.data(), err);
            drafter.drop_pending();
            Snap post2;
            if (!snap(a, post2)) return false;
            gate(r2 == DflyResult::ok && d2 == d && c2 == c, "deterministic_ids", step);
            gate(post2.mine == post.mine && post2.prefix == pre.prefix, "deterministic_kv", step);
        }
        out = d;
        std::fflush(stdout);
        return true;
    };

    int a = depth;
    if (synthetic) {
        // A capture used as a container: one random hidden row, then a synthetic selection.
        DflyCapture syn;
        syn.mode = DflyCapture::Mode::prefill_tail;
        syn.sel_blocks.assign(L.begin(), L.end());
        std::sort(syn.sel_blocks.begin(), syn.sel_blocks.end());
        if (!syn.init(g, 1, err)) { std::fprintf(stderr, "hy4_flash: %s\n", err.c_str()); return 2; }
        uint64_t st = 0x9E3779B97F4A7C15ull;
        const auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
        std::vector<float> h((std::size_t) g.hidden_dim);
        for (float& x : h) {   // roughly unit Gaussian, Irwin-Hall of 4
            double s = 0;
            for (int i = 0; i < 4; ++i) s += (double) (rnd() >> 11) / 9007199254740992.0;
            x = (float) ((s - 2.0) * std::sqrt(3.0));
        }
        cudaMemcpy(syn.hidden, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        const int p = a - 1, grp = p / g.idx_kpool;
        // (ii): up to 511 random distinct earlier groups in ascending order, then the tail, -1 padded.
        std::vector<int32_t> sel((std::size_t) syn.sel_cap, -1);
        {
            std::vector<int> groups;
            for (int x = 0; x < grp; ++x)
                if (rnd() % 3 != 0) groups.push_back(x);
            if ((int) groups.size() > g.idx_top_k / g.idx_kpool - 1) groups.resize((std::size_t) (g.idx_top_k / g.idx_kpool - 1));
            std::size_t at = 0;
            for (int x : groups)
                for (int q = 0; q < g.idx_kpool; ++q) sel[at++] = x * g.idx_kpool + q;
            at = (std::size_t) (g.idx_top_k - g.idx_kpool);
            for (int q = 0; q <= p % g.idx_kpool; ++q) sel[at + (std::size_t) q] = grp * g.idx_kpool + q;
        }
        for (int engaged = 0; engaged < 2; ++engaged) {
            syn.valid = true;
            syn.pos_begin = p;
            syn.n_rows = 1;
            syn.engaged = engaged != 0;
            syn.n_sel = engaged ? g.idx_top_k : 0;
            for (void* sp : syn.sel) cudaMemcpy(sp, sel.data(), (std::size_t) g.idx_top_k * 4, cudaMemcpyHostToDevice);
            syn.generation += 1;
            DflyContext ctx;
            if (!dfly_context_from_capture(syn, 0, L, ctx, err)) { std::fprintf(stderr, "hy4_flash: %s\n", err.c_str()); return 2; }
            std::vector<int32_t> d;
            if (!checked(engaged, anchor, a, ctx, d, true)) return 2;
        }
    } else {
        std::vector<std::vector<int32_t>> drafts;
        std::vector<int32_t> gen{anchor};   // gen[s] is the anchor of step s
        for (int s = 0; s <= steps; ++s) {
            DflyContext ctx;
            if (!dfly_context_from_capture(cap, 0, L, ctx, err)) { std::fprintf(stderr, "hy4_flash: %s\n", err.c_str()); return 2; }
            std::vector<int32_t> d;
            if (!checked(s, anchor, a, ctx, d, s == 0)) return 2;
            drafts.push_back(d);
            if (s == steps) break;
            // one greedy target step on the anchor, capturing its row for the next round
            history.push_back(anchor);
            ForwardOptions co = fo;
            co.history = &history;
            co.want_logits = true;
            co.logits_last_only = false;
            co.dfly = &cap;
            const std::vector<int32_t> one{anchor};
            if (!forward_prefill(path, g, pack, one, lg, err, co) || !cap.valid) {
                std::fprintf(stderr, "hy4_flash: --dfly-check AR step at %d: %s\n", a, err.c_str());
                return 2;
            }
            anchor = (int32_t) greedy.pick(lg.data(), vocab, history);
            if (anchor < 0) { std::fprintf(stderr, "hy4_flash: non-finite logits at %d\n", a); return 2; }
            gen.push_back(anchor);
            ++a;
        }
        // Teacher-forced acceptance against the target's own greedy continuation (reported, not gated).
        long rounds = 0, acc = 0;
        std::vector<long> reach((std::size_t) k, 0), hit((std::size_t) k, 0);
        for (std::size_t s = 0; s < drafts.size(); ++s) {
            if (s + (std::size_t) k >= gen.size()) break;
            int r = 0;
            for (int j = 0; j < k; ++j) {
                ++reach[(std::size_t) j];
                if (drafts[s][(std::size_t) j] != gen[s + 1 + (std::size_t) j]) break;
                ++hit[(std::size_t) j];
                ++r;
            }
            acc += r;
            ++rounds;
        }
        std::printf("DF_ACCEPT rounds=%ld mean_accepted=%.3f tau=%.3f per_position=", rounds,
                    rounds ? (double) acc / rounds : 0.0, rounds ? 1.0 + (double) acc / rounds : 0.0);
        for (int j = 0; j < k; ++j)
            std::printf("%s%ld/%ld", j ? "," : "", hit[(std::size_t) j], reach[(std::size_t) j]);
        std::printf("\n");
    }
    std::printf("DF_RESULT %s checks=%ld fails=%ld\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
    return fails == 0 ? 0 : 1;
}

}  // namespace

namespace {

/// Use the same DFly/Suffix request loop for CLI generation and serving.
int run_dfly_cli(const char* path, const Geometry& g, const char* pack, const std::vector<int32_t>& tokens,
                 const ForwardOptions& fo, DenseResidency& dense, KvCache& cache, const SamplerConfig& sc,
                 const std::vector<int32_t>& stop_ids, int max_new, const std::string& draft_model, int draft_max,
                 DflyWindow window, bool enable_suffix = false, const std::vector<int32_t>* prediction = nullptr) {
    if (draft_model.empty()) {
        std::printf("  draft          suffix (zero-VRAM copy drafter, k <= %d%s)\n",
                    draft_max, (prediction && !prediction->empty()) ? ", prediction seeded" : "");
    } else {
        std::printf("  draft          dfly%s, k <= %d, window %s, %s\n",
                    enable_suffix ? "+suffix" : "", draft_max, dfly_window_name(window),
                    draft_model.c_str());
    }
    std::fflush(stdout);
    std::string err;
    DflyRuntime rt;
    if (!draft_model.empty()) {
        if (!dfly_runtime_init(rt, g, err)) { std::fprintf(stderr, "\nhy4_flash: %s\n", err.c_str()); return 2; }
    }
    const char* dir = std::getenv("HY4_FLASH_LOGITS_DIR");
    const int64_t vocab = g.vocab_size;
    int step = 0;
    bool write_failed = false;
    DflyRequest req;
    req.prompt = &tokens;
    req.prediction = prediction;
    req.max_new = max_new;
    req.k_max = draft_max;
    req.window = window;
    req.enable_suffix = enable_suffix;
    req.stop_tokens = &stop_ids;
    req.sampler = sc;
    req.draft_path = draft_model;
    req.emit_uses_logits = (dir != nullptr);
#if defined(STRATA_HY4_FLASH_GPU_SAMPLER) && STRATA_HY4_FLASH_GPU_SAMPLER
    // W2-6: For sampled T>0 DFly decode (without --logits-dir), run GpuSampler directly on device_logits
    // (eliminating 3.86 MiB/round D2H logits copy + 6.5 ms/tok CPU std::sort(120832) while keeping exact
    // host filter order and SplitMix64 RNG sequence!).
    std::unique_ptr<GpuSampler> gpu_samp;
    if (!sc.greedy() && dir == nullptr) {
        gpu_samp = std::make_unique<GpuSampler>();
        gpu_samp->configure(sc);
        req.device_logits = true;
        req.pick = [gs = gpu_samp.get(), vocab](const float* d_row, const std::vector<int32_t>& h) -> int64_t {
            return static_cast<int64_t>(gs->pick(d_row, static_cast<int>(vocab), h));
        };
    }
#endif
    req.emit = [&](int32_t, const float* row) {
        if (dir != nullptr) {
            char file[2048];
            std::snprintf(file, sizeof file, "%s/step-%03d.f32", dir, step);
            std::FILE* f = std::fopen(file, "wb");
            const bool ok = f != nullptr && std::fwrite(row, sizeof(float), (std::size_t) vocab, f) == (std::size_t) vocab;
            if (f != nullptr) std::fclose(f);
            if (!ok) { std::fprintf(stderr, "\nhy4_flash: cannot write %s\n", file); write_failed = true; return false; }
        }
        ++step;
        return true;
    };
    std::vector<int32_t> produced;
    DflyStats st;
    const DflyFinish fin = dfly_generate(path, g, pack, fo, dense, cache, rt, req, produced, st, err);
    std::printf("  dfly           finish %s; %ld rounds, offered %ld, accepted %ld, tau %s; %ld one-row steps, "
                "%ld fallbacks\n",
                dfly_finish_name(fin), st.rounds, st.offered, st.accepted,
                st.rounds > 0 ? std::to_string((double) st.round_outputs / (double) st.rounds).c_str() : "undefined",
                st.ar_steps, st.fallbacks);
    if (st.suffix_proposed > 0)
        std::printf("                 suffix proposed %ld, accepted %ld (%.1f%%)\n",
                    st.suffix_proposed, st.suffix_accepted,
                    100.0 * double(st.suffix_accepted) / double(st.suffix_proposed));
    if (window != DflyWindow::fixed)
        std::printf("                 drafted %ld, verify cut in %ld rounds, none verified in %ld\n", st.drafted,
                    st.gated, st.kv0_chosen);
    std::printf("                 per position");
    for (std::size_t i = 0; i < st.reach.size(); ++i) std::printf(" %ld/%ld", st.hit[i], st.reach[i]);
    std::printf("; (k,r)");
    for (const auto& kv : st.kr) std::printf(" (%d,%d):%ld", kv.first.first, kv.first.second, kv.second);
    std::printf("; rounds by kv");
    for (std::size_t i = 0; i < st.k_rounds.size(); ++i) std::printf("%s%ld", i ? "/" : " ", st.k_rounds[i]);
    std::printf("\n");
    const double dec_tok = produced.size() > 1 ? (double) (produced.size() - 1) : 0.0;
    std::printf("                 prefill %.0f ms; decode %.0f ms for %.0f tokens (%.2f t/s; propose %.0f ms, "
                "verify %.0f ms)\n",
                st.prefill_ms, st.decode_ms, dec_tok, st.decode_ms > 0 ? dec_tok * 1e3 / st.decode_ms : 0.0,
                st.propose_ms, st.verify_ms);
    if (fin == DflyFinish::stop || fin == DflyFinish::length) {
        const auto fm2s = prefill_moe_v2_stats();
        const auto m2s = mat_v2_stats();
        const auto mlas = own::mla_hmma_legacy_stats();
        const auto vds = own::verify_dedup_stats();
        const auto b4s = own::bf16_gemv_r4_stats();
        const auto cs = cpu::fused_v2::dispatch_stats_snapshot();
        const auto dft = dfly_v2_telemetry();
        const auto v3t = forward_v3_telemetry();
        const auto miv2 = own::mla_indexer_v2_stats();
        const auto dph2 = own::dense_packed_hc_v2_stats();
        const auto ec2 = EngramRows::global_cache_v2_stats();
        const std::uint64_t saved_mib = forward_cache_complement_saved_bytes() >> 20;
        std::fprintf(stderr,
            "HY4_FLASH_V2_DISPATCH fm2_grp=%llu fm2_i8=%llu fm2_mxf=%llu fm2_q3k=%llu fm2_q2k=%llu "
            "fm2_dm16=%llu d_bf16=%llu d_w8a8=%llu d_w8blk=%llu dead_f16_skip=%llu leg_tc=%llu leg_mla=%llu "
            "vdedup_grp=%llu vdedup_gu=%llu vdedup_dn=%llu smem_iq=%llu bf16_r4=%llu bf16_wide=%llu "
            "cpu_gu_q=%llu cpu_vnni=%llu cpu_avx2=%llu cpu_dn=%llu cache_comp_saved_mib=%llu "
            "sam128k_q=%llu sam128k_h=%llu cost_lrn=%llu t1_sub=%llu t1_pub=%llu dev_hits_skip=%llu eng_skip=%llu "
            "mla_wr=%llu mla_fp8=%llu mla_q8p=%llu idx_tc2=%llu idx_rad=%llu idx_p2=%llu "
            "hc_pre2=%llu hc_red2=%llu hc_post2=%llu q8p_mv=%llu "
            "smoe16k=%llu smoe_mix=%llu smoe_cpu=%llu c4_pf=%llu pcie_g10=%llu l2_mib=%llu "
            "pin_embd=%llu out_q8=%llu q8p_t=%llu bf16_lm=%llu pdl_p=%llu async_rw=%llu ent_q=%llu zipf_w=%llu "
            "eng_c2_h=%llu eng_c2_m=%llu\n",
            (unsigned long long) fm2s.group_launches, (unsigned long long) fm2s.int8_gu_launches,
            (unsigned long long) fm2s.mxfp8_gu_launches, (unsigned long long) fm2s.q3k_folded_launches,
            (unsigned long long) fm2s.q2k_folded_launches, (unsigned long long) fm2s.combine_dm16_launches,
            (unsigned long long) m2s.bf16_direct_calls, (unsigned long long) m2s.w8a8_q8_calls,
            (unsigned long long) m2s.w8a8_arch_blocked, (unsigned long long) m2s.dead_f16_skipped,
            (unsigned long long) (fm2s.legacy_sm75_launches + fm2s.legacy_sm70_launches),
            (unsigned long long) (mlas.sm75_launches + mlas.sm70_launches),
            (unsigned long long) vds.group_calls, (unsigned long long) vds.gu_fused_calls,
            (unsigned long long) vds.down_calls, (unsigned long long) vds.smem_iq_calls,
            (unsigned long long) b4s.r4_calls, (unsigned long long) b4s.r4_wide_calls,
            (unsigned long long) cs.fused_gu_quant_calls, (unsigned long long) cs.fused_gu_vnni_hits,
            (unsigned long long) cs.fused_gu_avx2_hits, (unsigned long long) cs.fused_down_calls,
            (unsigned long long) saved_mib,
            (unsigned long long) dft.sam128k_queries, (unsigned long long) dft.sam128k_hits,
            (unsigned long long) dft.cost_learner_rounds,
            (unsigned long long) v3t.t1_submitted, (unsigned long long) v3t.t1_published,
            (unsigned long long) v3t.dev_hits_skip, (unsigned long long) v3t.engram_norm_skips,
            (unsigned long long) miv2.whole_row_mla_calls, (unsigned long long) miv2.fp8_mla_v2_calls,
            (unsigned long long) miv2.q8_planar_mla_calls, (unsigned long long) miv2.tc_score_bf16_calls,
            (unsigned long long) miv2.radix_topk_calls, (unsigned long long) miv2.fused_pool_multi_calls,
            (unsigned long long) dph2.hc_pre_v2_calls, (unsigned long long) dph2.r4_mmvq_calls,
            (unsigned long long) dph2.hc_post_v2_calls, (unsigned long long) dph2.q8_packed_calls,
            (unsigned long long) v3t.super_moe_16k_calls, (unsigned long long) v3t.super_moe_mixed_calls,
            (unsigned long long) v3t.super_moe_cpu_tail_experts, (unsigned long long) v3t.c4_l3_prefetches,
            (unsigned long long) v3t.pcie_probe_gbps_x10, (unsigned long long) v3t.l2_persist_mib_active,
            (unsigned long long) v3t.host_pinned_embd_active, (unsigned long long) v3t.output_q8_active,
            (unsigned long long) v3t.dense_q8_packed_tensors, (unsigned long long) v3t.bf16_lm_state_saved_mib,
            (unsigned long long) v3t.resident_pdl_passes, (unsigned long long) v3t.dfly_async_rewinds,
            (unsigned long long) v3t.entropy_quota_layers, (unsigned long long) v3t.zipf_warm_experts,
            (unsigned long long) ec2.hits, (unsigned long long) ec2.misses);
        {
            const auto c7s = vmm_kv::stats();
            const auto c8s = dfly_cond::stats();
            const auto c9s = sm120_moe::stats();
            const auto c10s = own::overlapped_moe_v2_stats();
            const auto c11s = own::wide_verify_w32_stats();
            std::fprintf(stderr,
                "HY4_FLASH_C7_C11_DISPATCH c7_vmm=%llu c7_grow=%llu c7_reclaim_mib=%llu c7_fp8=%llu "
                "c8_gpu_ver=%llu c8_d2h_saved_mib=%llu c8_c13_if=%llu c8_cond=%llu "
                "c9_ws_gu=%llu c9_ws_dn=%llu c9_fp4=%llu c9_l2_pins=%llu c9_l2_mib=%llu "
                "c10_zd_t0=%llu c10_ov2=%llu "
                "c11_w32_moe=%llu c11_w32_lg=%llu c11_w32_acc=%llu c11_w32_tok=%llu\n",
                (unsigned long long) c7s.arenas_vmm_active, (unsigned long long) c7s.vmm_grows,
                (unsigned long long) (c7s.reclaimed_vram_bytes >> 20), (unsigned long long) c7s.fp8_attend_calls,
                (unsigned long long) c8s.gpu_greedy_verify_rounds,
                (unsigned long long) (c8s.d2h_logits_bytes_saved >> 20),
                (unsigned long long) c8s.cuda13_if_captures, (unsigned long long) c8s.cond_graph_launches,
                (unsigned long long) c9s.tma_ws_gu_calls, (unsigned long long) c9s.tma_ws_down_calls,
                (unsigned long long) (c9s.mxfp4_tc_calls + c9s.nvfp4_tc_calls),
                (unsigned long long) c9s.l2_pin_calls, (unsigned long long) (c9s.l2_pinned_bytes >> 20),
                (unsigned long long) c10s.zero_doorbell_tier0_layers, (unsigned long long) c10s.layers_launched,
                (unsigned long long) c11s.wide_moe_calls, (unsigned long long) c11s.wide_logits_calls,
                (unsigned long long) c11s.wide_accept_calls, (unsigned long long) c11s.total_wide_tokens);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            const auto s86 = ampere_sm86::stats();
            const auto s89 = ada_fp8::stats();
            const auto svh = own::vhead_bitplane_stats();
            const auto ssl = own::slab_tierpool_v2_stats();
            const auto slm = fused_moe_legacy_v2::stats();
            const auto sli = own::indexer_hmma_legacy_stats();
            const auto sp1m = pgemm::pascal_dp4a_moe_stats();
            const auto sp1d = own::pascal_sm61_decode_mla_stats();
            const auto sp0  = sm60::pascal_sm60_hfma2_stats();
            std::fprintf(stderr,
                "HY4_FLASH_PB_DISPATCH sm86_moe_gu=%llu sm86_moe_dn=%llu pb_q8_gemm=%llu "
                "ada_fp8_f32=%llu ada_fp8_f16=%llu ada_l2_pins=%llu ada_l2_mib=%llu "
                "vhead_calls=%llu vhead_toks=%llu "
                "slab_layers=%llu slab_res=%llu slab_miss=%llu slab_h2d_mib=%llu fetch_pulls=%llu fetch_hits=%llu "
                "leg_moe_70=%llu leg_moe_75=%llu leg_bf16=%llu leg_idx_70=%llu leg_idx_75=%llu leg_idx_2s=%llu "
                "p61_moe=%llu p61_q8=%llu p61_bf16=%llu p61_mv=%llu p61_mla=%llu "
                "p60_gemm=%llu p60_fp16=%llu p60_mv=%llu p60_mla=%llu\n",
                (unsigned long long) s86.moe_gu_launches, (unsigned long long) s86.moe_down_launches,
                (unsigned long long) s86.dense_q8_gemm_calls,
                (unsigned long long) s89.dense_fp8_f32acc_calls, (unsigned long long) s89.dense_fp8_f16acc_calls,
                (unsigned long long) s89.l2_pin_calls, (unsigned long long) (s89.l2_pinned_bytes >> 20),
                (unsigned long long) svh.calls, (unsigned long long) svh.tokens_scored,
                (unsigned long long) ssl.slab_layers_run, (unsigned long long) ssl.slab_resident_bound,
                (unsigned long long) ssl.slab_misses_streamed, (unsigned long long) (ssl.slab_bytes_h2d >> 20),
                (unsigned long long) ssl.fetch_graph_pulls, (unsigned long long) ssl.fetch_all_hit_skips,
                (unsigned long long) slm.sm70_gu_launches, (unsigned long long) slm.sm75_gu_launches,
                (unsigned long long) slm.bf16_batched_gemms,
                (unsigned long long) sli.sm70_hmma_calls, (unsigned long long) sli.sm75_hmma_calls,
                (unsigned long long) sli.two_stage_calls,
                (unsigned long long) sp1m.moe_launches, (unsigned long long) sp1m.dense_q8_launches,
                (unsigned long long) sp1m.bf16_sgemm_launches,
                (unsigned long long) (sp1d.mmvq_launches + sp1d.mmvq_pair_launches + sp1d.mmvq_grouped_launches),
                (unsigned long long) sp1d.mla_partial_launches,
                (unsigned long long) sp0.gemm_launches, (unsigned long long) sp0.fp16_cublas_launches,
                (unsigned long long) sp0.mmvq_launches, (unsigned long long) sp0.mla_partial_launches);
            const auto idxs = indexer_stats();
            const auto kv3s = kv_resident_3zone_stats();
            const auto dv3s = dfly_turbo_v3_stats();
            const auto smv3 = own::sm120_v3_stats();
            std::fprintf(stderr,
                "HY4_FLASH_WAVE23_DISPATCH idx_cert132=%llu kv3z_gather=%llu kv3z_dfly_slab=%llu "
                "kv3z_vram_rows=%llu kv3z_pcie_rows=%llu kv_ssd_wr=%llu kv_ssd_rd=%llu "
                "dfly_lm2bit=%llu hc_trans_v2=%llu sm86_xor_mla=%llu dfly_t_cal=%llu "
                "w32_moe=%llu w32_tok=%llu sm120_v3_xl=%llu sm120_v3_tok=%llu pin_embd=%llu\n",
                (unsigned long long) idxs.cert132_hits,
                (unsigned long long) kv3s.gather_calls,
                (unsigned long long) kv3s.dfly_slab_hits,
                (unsigned long long) kv3s.l0_l1_vram_rows,
                (unsigned long long) kv3s.pcie_gather_rows,
                (unsigned long long) kv3s.ssd_pages_written,
                (unsigned long long) kv3s.ssd_pages_fetched,
                (unsigned long long) dv3s.lm2bit_rounds,
                (unsigned long long) dph2.hc_transition_v2_calls,
                (unsigned long long) miv2.sm86_xor_mla_calls,
                (unsigned long long) dft.t_cal_updates,
                (unsigned long long) c11s.wide_moe_calls,
                (unsigned long long) c11s.total_wide_tokens,
                (unsigned long long) smv3.xl_moe_calls,
                (unsigned long long) smv3.xl_moe_tokens,
                (unsigned long long) v3t.host_pinned_embd_active);
            const auto l8s = lm8k::layer_major_8k_stats();
            const auto sds = selective_dense_pp::stats();
            std::fprintf(stderr,
                "HY4_FLASH_PP_TURBO_DISPATCH lm8k_pipes=%llu lm8k_layers=%llu lm8k_toks=%llu "
                "lm8k_res=%llu lm8k_cold=%llu lm8k_slabs=%llu lm8k_ov=%llu lm8k_xlpf=%llu lm8k_sbreuse=%llu "
                "lm8k_h2d_mib=%llu lm8k_saved_h2d_mib=%llu lm8k_avoided_d2d_mib=%llu "
                "sel_fast=%llu sel_exact=%llu sel_sm120_lt=%llu sel_sm120_nat=%llu sel_sm89_fp8=%llu "
                "sel_sm86_i8=%llu sel_sm86_w8blk=%llu sel_gb10_blk=%llu sel_act_q=%llu sel_act_reuse=%llu "
                "unabsorbed_swa=%llu\n",
                (unsigned long long) l8s.pipes_initialized, (unsigned long long) l8s.layers_executed,
                (unsigned long long) l8s.tokens_processed, (unsigned long long) l8s.resident_experts_bound,
                (unsigned long long) l8s.cold_experts_streamed, (unsigned long long) l8s.cold_slabs_launched,
                (unsigned long long) l8s.attn_overlapped_slabs, (unsigned long long) l8s.cross_layer_prefetches,
                (unsigned long long) l8s.subbatch_reuses, (unsigned long long) (l8s.bytes_h2d_actual >> 20),
                (unsigned long long) (l8s.bytes_h2d_saved_1pass >> 20), (unsigned long long) (l8s.bytes_d2d_avoided >> 20),
                (unsigned long long) sds.classified_fast_calls, (unsigned long long) sds.classified_exact_calls,
                (unsigned long long) sds.sm120_mxfp8_lt_calls, (unsigned long long) sds.sm120_mxfp8_native_calls,
                (unsigned long long) sds.sm89_fp8_calls, (unsigned long long) sds.sm86_block32_i8_calls,
                (unsigned long long) sds.sm86_w8a8_blocked, (unsigned long long) sds.gb10_blocked,
                (unsigned long long) sds.act_quant_calls, (unsigned long long) sds.act_quant_reused,
                (unsigned long long) sds.unabsorbed_swa_calls);
#endif
        }
        if (!fo.expert_stats_out_path.empty()) {
            std::string serr;
            if (!forward_expert_stats_dump(dense, fo.expert_stats_out_path, serr))
                std::fprintf(stderr, "hy4_flash: --expert-stats-out failed: %s\n", serr.c_str());
        }
        std::printf("  generated     ");
        for (int32_t t : produced) std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }
    if (write_failed) return 2;
    std::fprintf(stderr, "\nhy4_flash: %s\n", err.empty() ? dfly_finish_name(fin) : err.c_str());
    return fin == DflyFinish::restart_worker ? 3 : 2;
}

/// Plan 3 X2/X3 standalone out-of-process peer expert worker (`--peer-worker` / `--hy4-remote-peer-server`).
/// Supports BOTH CUDA GPU execution (`--peer-worker-device <dev>`, default 0 when a CUDA device is present)
/// so heterogeneous/older GPUs (e.g. Tesla P40 in a second process) run experts on GPU, AND CPU fallback (`--peer-worker-cpu`)!
int run_peer_worker(const std::string& model_gguf, const Geometry& g, const std::string& spec,
                    int gpu_dev = 0) {
    try {
        ModelFile mf(model_gguf);
        const int n_blocks = (int)g.layers.size() - g.n_mtp_blocks;
        const int n_expert = g.n_experts;
        const char* roles[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        struct LayerInfo {
            bool valid = false;
            cpu::NativeFmt fmt{};
            int type[3] = {0, 0, 0};
            uint64_t base[3] = {};
            std::size_t stride[3] = {};
        };
        std::vector<LayerInfo> layers((std::size_t)n_blocks);
        for (int il = 0; il < n_blocks; ++il) {
            if (g.layers[(std::size_t)il].expert_ordinal < 0) continue;
            const std::string pfx = "blk." + std::to_string(il) + ".";
            const TensorInfo* ti[3] = {mf.info(pfx + roles[0]), mf.info(pfx + roles[1]), mf.info(pfx + roles[2])};
            if (!ti[0] || !ti[1] || !ti[2]) continue;
            auto& li = layers[(std::size_t)il];
            std::string why;
            if (!CpuExperts::make_format(ti[0]->type, ti[1]->type, ti[2]->type,
                                         ti[0]->shape[0], ti[0]->shape[1], g.swiglu_clamp, li.fmt, why, true))
                continue;
            for (int r = 0; r < 3; ++r) {
                li.type[r] = (int)ti[r]->type;
                li.base[r] = mf.data_start() + ti[r]->offset;
                li.stride[r] = (std::size_t)(hy4_tensor_payload_bytes(*ti[r]) / (uint64_t)n_expert);
            }
            li.valid = true;
        }
        const int hw = std::max(4, (int)std::thread::hardware_concurrency() / 2);
        CpuExperts cpu(hw);

        // X2 CUDA GPU worker context: caches as many (block, expert) blobs in VRAM as fit in 80% free VRAM,
        // with a 1-expert dynamic staging slot for uncached overflow experts so ALL experts run on GPU!
        struct GpuWorkerCtx {
            bool active = false;
            int dev = -1;
            cudaStream_t st = nullptr;
            void* d_in = nullptr;
            void* d_x_q8 = nullptr;
            float* d_gate = nullptr;
            float* d_up = nullptr;
            void* d_ff_q8 = nullptr;
            float* d_out = nullptr;
            uint8_t* d_stage = nullptr;
            std::size_t stage_cap = 0;
            uint8_t* d_arena = nullptr;
            std::size_t arena_bytes = 0;
            std::vector<uint8_t*> vram_ptr;  // [n_blocks * n_expert] -> device blob [gate|up|down] or nullptr
            std::size_t cached_count = 0;
            std::size_t total_experts = 0;

            bool init(int device, const ModelFile& mf, const std::vector<LayerInfo>& layers,
                      int n_blocks, int n_expert, int dim, int ff) {
                if (device < 0) return false;
                int ndev = 0;
                if (cudaGetDeviceCount(&ndev) != cudaSuccess || device >= ndev) return false;
                if (cudaSetDevice(device) != cudaSuccess) return false;
                if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
                std::size_t max_exp_b = 0;
                for (int il = 0; il < n_blocks; ++il) {
                    if (!layers[(std::size_t)il].valid) continue;
                    const auto& li = layers[(std::size_t)il];
                    const std::size_t eb = ((li.stride[0] + 15) & ~std::size_t(15)) +
                                           ((li.stride[1] + 15) & ~std::size_t(15)) +
                                           ((li.stride[2] + 15) & ~std::size_t(15));
                    max_exp_b = std::max(max_exp_b, eb);
                    total_experts += (std::size_t)n_expert;
                }
                if (max_exp_b == 0) return false;
                stage_cap = max_exp_b;
                const std::size_t x_q8_b = own::act_size(dim, 1);
                const std::size_t ff_q8_b = own::act_size(ff, 1);
                if (cudaMalloc(&d_in, (std::size_t)dim * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_x_q8, x_q8_b) != cudaSuccess ||
                    cudaMalloc(&d_gate, (std::size_t)ff * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_up, (std::size_t)ff * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_ff_q8, ff_q8_b) != cudaSuccess ||
                    cudaMalloc(&d_out, (std::size_t)dim * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_stage, stage_cap) != cudaSuccess) {
                    cleanup();
                    return false;
                }
                std::size_t vfree = 0, vtot = 0;
                if (own::mem_info(&vfree, &vtot) == cudaSuccess && vfree > (512u << 20)) {
                    std::size_t budget = static_cast<std::size_t>(double(vfree - (384u << 20)) * 0.85);
                    if (const char* cap = std::getenv("STRATA_HY4_FLASH_PEER_WORKER_VRAM_GIB")) {
                        const double gib = std::atof(cap);
                        if (gib >= 0.0) budget = std::min(budget, static_cast<std::size_t>(gib * double(1ull << 30)));
                    }
                    if (budget >= max_exp_b && cudaMalloc(&d_arena, budget) == cudaSuccess) {
                        arena_bytes = budget;
                        vram_ptr.assign((std::size_t)n_blocks * (std::size_t)n_expert, nullptr);
                        std::size_t off = 0;
                        std::vector<uint8_t> tmp(max_exp_b);
                        for (int il = 0; il < n_blocks; ++il) {
                            if (!layers[(std::size_t)il].valid) continue;
                            const auto& li = layers[(std::size_t)il];
                            const std::size_t s0 = (li.stride[0] + 15) & ~std::size_t(15);
                            const std::size_t s1 = (li.stride[1] + 15) & ~std::size_t(15);
                            const std::size_t s2 = (li.stride[2] + 15) & ~std::size_t(15);
                            const std::size_t eb = s0 + s1 + s2;
                            for (int e = 0; e < n_expert && off + eb <= arena_bytes; ++e) {
                                const void* p0 = mf.at(li.base[0] + (uint64_t)e * li.stride[0], li.stride[0]);
                                const void* p1 = mf.at(li.base[1] + (uint64_t)e * li.stride[1], li.stride[1]);
                                const void* p2 = mf.at(li.base[2] + (uint64_t)e * li.stride[2], li.stride[2]);
                                if (!p0 || !p1 || !p2) break;
                                std::memcpy(tmp.data(), p0, li.stride[0]);
                                std::memcpy(tmp.data() + s0, p1, li.stride[1]);
                                std::memcpy(tmp.data() + s0 + s1, p2, li.stride[2]);
                                if (cudaMemcpyAsync(d_arena + off, tmp.data(), eb, cudaMemcpyHostToDevice, st) != cudaSuccess)
                                    break;
                                vram_ptr[(std::size_t)il * (std::size_t)n_expert + (std::size_t)e] = d_arena + off;
                                off += eb;
                                ++cached_count;
                            }
                        }
                        (void) cudaStreamSynchronize(st);
                    }
                }
                dev = device;
                active = true;
                return true;
            }
            bool compute(int block, const LayerInfo& li, const ModelFile& mf, int n_expert,
                         const int32_t* ids, int count, int dim, float clamp,
                         const float* input, float* outputs) {
                if (!active) return false;
                if (cudaSetDevice(dev) != cudaSuccess) return false;
                if (cudaMemcpyAsync(d_in, input, (std::size_t)dim * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess)
                    return false;
                own::quantize_act(static_cast<const float*>(d_in), d_x_q8, dim, 1, st);
                const int ff = (int)li.fmt.n_ff;
                const std::size_t s0 = (li.stride[0] + 15) & ~std::size_t(15);
                const std::size_t s1 = (li.stride[1] + 15) & ~std::size_t(15);
                for (int i = 0; i < count; ++i) {
                    const int id = ids[i];
                    if (id < 0 || id >= n_expert) return false;
                    const std::size_t key = (std::size_t)block * (std::size_t)n_expert + (std::size_t)id;
                    const uint8_t* blob = (!vram_ptr.empty() && key < vram_ptr.size()) ? vram_ptr[key] : nullptr;
                    if (!blob) {
                        const void* p0 = mf.at(li.base[0] + (uint64_t)id * li.stride[0], li.stride[0]);
                        const void* p1 = mf.at(li.base[1] + (uint64_t)id * li.stride[1], li.stride[1]);
                        const void* p2 = mf.at(li.base[2] + (uint64_t)id * li.stride[2], li.stride[2]);
                        if (!p0 || !p1 || !p2) return false;
                        if (cudaMemcpyAsync(d_stage, p0, li.stride[0], cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(d_stage + s0, p1, li.stride[1], cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(d_stage + s0 + s1, p2, li.stride[2], cudaMemcpyHostToDevice, st) != cudaSuccess)
                            return false;
                        blob = d_stage;
                    }
                    own::mmvq(li.type[0], blob, d_x_q8, d_gate, dim, ff, 1, st);
                    own::mmvq(li.type[1], blob + s0, d_x_q8, d_up, dim, ff, 1, st);
                    if (clamp > 0.0f)
                        own::swiglu_clamp_quantize_act(d_gate, d_up, d_ff_q8, ff, 1, clamp, st);
                    else
                        own::swiglu_quantize_act(d_gate, d_up, d_ff_q8, ff, 1, st);
                    own::mmvq(li.type[2], blob + s0 + s1, d_ff_q8, d_out, ff, dim, 1, st);
                    if (cudaMemcpyAsync(outputs + (std::size_t)i * dim, d_out,
                                        (std::size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess)
                        return false;
                }
                return cudaStreamSynchronize(st) == cudaSuccess;
            }
            void cleanup() {
                if (dev >= 0) (void) cudaSetDevice(dev);
                if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); st = nullptr; }
                if (d_in)    { cudaFree(d_in); d_in = nullptr; }
                if (d_x_q8)  { cudaFree(d_x_q8); d_x_q8 = nullptr; }
                if (d_gate)  { cudaFree(d_gate); d_gate = nullptr; }
                if (d_up)    { cudaFree(d_up); d_up = nullptr; }
                if (d_ff_q8) { cudaFree(d_ff_q8); d_ff_q8 = nullptr; }
                if (d_out)   { cudaFree(d_out); d_out = nullptr; }
                if (d_stage) { cudaFree(d_stage); d_stage = nullptr; }
                if (d_arena) { cudaFree(d_arena); d_arena = nullptr; }
                vram_ptr.clear();
                active = false;
            }
            ~GpuWorkerCtx() { cleanup(); }
        } gpu;

        if (gpu_dev >= 0) {
            (void) gpu.init(gpu_dev, mf, layers, n_blocks, n_expert, g.expert_dim, g.expert_ff);
        }

        RemotePeerServer srv;
        std::atomic<bool> stop{false};
        std::string serr;
        if (gpu.active) {
            std::fprintf(stderr, "HY4_FLASH_PEER_WORKER mode=cuda dev=%d listening=%s cached_experts=%zu/%zu vram_mib=%.1f blocks=%d\n",
                         gpu.dev, spec.c_str(), gpu.cached_count, gpu.total_experts,
                         gpu.arena_bytes / 1048576.0, n_blocks);
        } else {
            std::fprintf(stderr, "HY4_FLASH_PEER_WORKER mode=cpu listening=%s threads=%d blocks=%d\n",
                         spec.c_str(), hw, n_blocks);
        }
        const bool ok = srv.listen_and_serve(
            spec,
            [&](int block, const int32_t* ids, int count, int dim, const float* input, float* outputs) -> bool {
                if (block < 0 || block >= n_blocks || !layers[(std::size_t)block].valid || count <= 0 || count > 16)
                    return false;
                const auto& li = layers[(std::size_t)block];
                if (dim != (int)li.fmt.n_embd) return false;
                if (gpu.active && gpu.compute(block, li, mf, n_expert, ids, count, dim, g.swiglu_clamp, input, outputs))
                    return true;
                const uint8_t* gates[16] = {};
                const uint8_t* ups[16] = {};
                const uint8_t* downs[16] = {};
                int ranks[16] = {};
                for (int i = 0; i < count; ++i) {
                    const int id = ids[i];
                    if (id < 0 || id >= n_expert) return false;
                    ranks[i] = i;
                    gates[i] = static_cast<const uint8_t*>(mf.at(li.base[0] + (uint64_t)id * li.stride[0], li.stride[0]));
                    ups[i]   = static_cast<const uint8_t*>(mf.at(li.base[1] + (uint64_t)id * li.stride[1], li.stride[1]));
                    downs[i] = static_cast<const uint8_t*>(mf.at(li.base[2] + (uint64_t)id * li.stride[2], li.stride[2]));
                    if (!gates[i] || !ups[i] || !downs[i]) return false;
                }
                std::string cerr;
                return cpu.compute(li.fmt, gates, ups, downs, ranks, count, input, outputs, cerr);
            },
            &stop, serr);
        if (!ok) {
            std::fprintf(stderr, "HY4_FLASH_PEER_WORKER error: %s\n", serr.c_str());
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "HY4_FLASH_PEER_WORKER fatal: %s\n", e.what());
        return 2;
    }
}

}  // namespace

namespace {
int run_impl(int argc, char** argv);
}

namespace {

// A failure that reaches the top of the engine (an exception from a kernel launch such as "rope_norm: out of memory"
// used to end in std::terminate with only the runtime's text) is reported once, with what the user can change.
// The process then ends with std::_Exit: the device may be in a failed state, where static destructors can hang.
// Under --serve the line the server reads as an engine death ("ERR fatal GPU error: ...") is printed as well.
bool g_serving = false;

[[noreturn]] void fail_with(const std::string& what) {
    const bool oom = what.find("out of memory") != std::string::npos;
    std::fprintf(stderr, "\nhy4_flash: %s\n", what.c_str());
    if (oom)
        std::fprintf(stderr,
                     "hy4_flash: the GPU ran out of memory. The expert pool (--expert-vram), the context (--context), the KV format "
                     "(STRATA_HY4_FLASH_KV: q8_0 takes less than f16), the prefill chunk (STRATA_HY4_FLASH_PREFILL_CHUNK) and the "
                     "prompt length share the card. Lower the expert pool or the chunk, or let `strata.py launch --plan` size them "
                     "together for this card, KV format and context.\n");
    std::fflush(stderr);
    if (g_serving) {
        std::printf("ERR fatal GPU error: %s\n", what.c_str());
        std::fflush(stdout);
        std::_Exit(3);
    }
    std::_Exit(2);
}

[[noreturn]] void on_terminate() {
    std::string what = "terminated";
    if (const std::exception_ptr p = std::current_exception()) {
        try {
            std::rethrow_exception(p);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
            what = "unknown exception";
        }
    }
    fail_with(what);
}

}  // namespace

int run(int argc, char** argv) {
    g_serving = has_flag(argc, argv, "--serve");
    std::set_terminate(on_terminate);   // exceptions that leave a worker thread end here too
    try {
        return run_impl(argc, argv);
    } catch (const std::exception& e) {
        fail_with(e.what());
    }
}

namespace {
int run_impl(int argc, char** argv) {
#if defined(_WIN32)
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
#else
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
    const bool strict_serve = has_flag(argc, argv, "--engine-builder");
    execution::ExecutionRequest requested{};
    if (strict_serve) {
        if (!g_serving) {
            std::fprintf(stderr, "hy4_flash: --engine-builder requires --serve\n");
            return 2;
        }
        requested.backend = serve_backend();
        if (has_flag(argc, argv, "--parallel")) {
            const char* n = flag_value(argc, argv, "--parallel");
            if (!n || std::strcmp(n, "1") != 0) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder requires --parallel 1 for serial serve\n");
                return 2;
            }
        }
        if (const char* ctx_arg = flag_value(argc, argv, "--context")) {
            int context = 0;
            const auto* end = ctx_arg + std::strlen(ctx_arg);
            const auto parsed = std::from_chars(ctx_arg, end, context);
            if (parsed.ec != std::errc{} || parsed.ptr != end || context < 64) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder pre-load rejected --context %s (must be >= 64)\n", ctx_arg);
                return 2;
            }
        }
        const char* pre_draft = flag_value(argc, argv, "--draft");
        const bool pre_draft_on = pre_draft != nullptr &&
                                  std::strcmp(pre_draft, "off") != 0 && std::strcmp(pre_draft, "none") != 0;
        if (has_flag(argc, argv, "--mtp")) {
            if (pre_draft_on) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder pre-load rejected --mtp with --draft %s\n", pre_draft);
                return 2;
            }
            if (const char* dt = flag_value(argc, argv, "--draft-tokens")) {
                int k = 0;
                const auto* end = dt + std::strlen(dt);
                const auto parsed = std::from_chars(dt, end, k);
                if (parsed.ec != std::errc{} || parsed.ptr != end || k < 1 || k > kMaxMtpDraftTokens) {
                    std::fprintf(stderr, "hy4_flash: EngineBuilder pre-load rejected --draft-tokens %s (expected 1..%d)\n",
                                 dt, kMaxMtpDraftTokens);
                    return 2;
                }
            }
        }
        if (const char* kv_arg = flag_value(argc, argv, "--kv")) {
            int parsed_kv = kKvF16;
            if (!kv_cache_parse_format(kv_arg, parsed_kv)) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder pre-load rejected unknown --kv %s\n", kv_arg);
                return 2;
            }
            if (parsed_kv == kKvF32 && pre_draft_on) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder pre-load rejected --kv %s with --draft %s\n",
                             kv_arg, pre_draft);
                return 2;
            }
        }
        if (has_flag(argc, argv, "--vision-shard")) requested.required.vision = execution::VisionMode::exclusive;
    }
    const char* path = model_path(argc, argv);
    if (path == nullptr) {
        std::fprintf(stderr, "hy4_flash: no --model / --native; this path is only reached with one\n");
        return 2;
    }
    // #12158: Detect legacy `.strata` packs immediately with an actionable message instead of `not a GGUF file (bad magic)`.
    {
        std::ifstream probe(path, std::ios::binary);
        char magic[8] = {};
        const std::string pstr(path);
        const bool ext_strata = pstr.size() >= 7 && pstr.compare(pstr.size() - 7, 7, ".strata") == 0;
        const bool magic_strata = probe.read(magic, 8) && std::memcmp(magic, "STRATA\0\x01", 8) == 0;
        if (magic_strata || ext_strata) {
            std::fprintf(stderr,
                         "hy4_flash: %s is a legacy Hy4-Flash .strata pack, not a GGUF file; "
                         "this binary (`strata-hy4-gguf`) runs Hy4.1-Flash GGUF files. "
                         "Run `.strata` SQ packs with the `.strata`-capable `strata-hy4` binary, "
                         "or switch to a Hy4.1-Flash GGUF build.\n",
                         path);
            return 2;
        }
    }

    // --hy4-device N / STRATA_HY4_FLASH_DEVICE: run on that CUDA device (the guard makes it current for the whole call and puts the old one back).
    // Not given: no cudaSetDevice at all, the engine runs on the process default exactly as before. --hy4-peer-device N /
    // STRATA_HY4_FLASH_PEER_DEVICE only records a second device and makes the engine's pinned host memory Portable; nothing uses the peer yet.
    std::optional<own::DeviceGuard> device_guard;
    struct DeviceOptionsReset {
        bool armed = false;
        ~DeviceOptionsReset() {
            if (armed) {
                own::set_selected_device(-1);
                own::set_peer_device(-1);
                own::set_peer_portable(false);
            }
        }
    } device_options_reset;
    {
        const auto parse_device = [&](const char* flag, const char* env, int& out) -> int {   // 0 not given, 1 ok, -1 bad
            const char* v = flag_value(argc, argv, flag);
            if (v == nullptr) v = std::getenv(env);
            if (v == nullptr || *v == '\0') return 0;
            char* end = nullptr;
            const long d = std::strtol(v, &end, 10);
            int n = 0;
            if (*end != '\0' || d < 0 || cudaGetDeviceCount(&n) != cudaSuccess || d >= n) {
                cudaGetLastError();
                std::fprintf(stderr, "hy4_flash: %s / %s: '%s' is not a CUDA device index (this machine has %d)\n", flag, env, v, n);
                return -1;
            }
            out = (int) d;
            return 1;
        };
        int dev = -1, peer = -1;
        const int r = parse_device("--hy4-device", "STRATA_HY4_FLASH_DEVICE", dev);
        const int rp = parse_device("--hy4-peer-device", "STRATA_HY4_FLASH_PEER_DEVICE", peer);
        if (r < 0 || rp < 0) return 2;
        if (r > 0) {
            device_options_reset.armed = true;
            own::set_selected_device(dev);
            device_guard.emplace(dev);
        }
        if (rp > 0) {
            int primary = 0;
            cudaGetDevice(&primary);
            if (peer == primary) {
                std::fprintf(stderr, "hy4_flash: --hy4-peer-device must differ from the engine's device (%d)\n", primary);
                return 2;
            }
            device_options_reset.armed = true;
            own::set_peer_device(peer);
            const char* pt_env = std::getenv("STRATA_HY4_FLASH_PEER_TIER");
            const bool use_peer_tier = (!pt_env || std::atoi(pt_env) != 0);
            // PeerExpertTier allocates its own cudaHostAllocPortable buffers explicitly;
            // keeping GPU 0 private async buffers non-portable avoids CUDA copy-engine serialization.
            own::set_peer_portable(!use_peer_tier);
            std::fprintf(stderr, "hy4_flash: --hy4-peer-device enabled (primary CUDA%d, peer CUDA%d, mode=%s)\n",
                         primary, peer, use_peer_tier ? "peer_tier" : "peer_dev");
        }
    }

    ForwardOptions fo{};
    const ArchTuning arch_cfg = detect_arch_tuning();
    fo.decode_graphs = arch_cfg.decode_graphs_default;
    if (has_flag(argc, argv, "--decode-graphs")) fo.decode_graphs = true;
    if (has_flag(argc, argv, "--no-decode-graphs")) fo.decode_graphs = false;
    if (has_flag(argc, argv, "--dense-q8")) fo.dense_q8 = 1;
    if (has_flag(argc, argv, "--no-dense-q8")) fo.dense_q8 = 0;
    if (const char* gm = flag_value(argc, argv, "--gpu-mode")) {
        const std::string mode(gm);
        if (mode == "single") fo.gpu_mode = 0;
        else if (mode == "peer") fo.gpu_mode = 1;
        else if (mode == "layer-split") fo.gpu_mode = 2;
        else {
            std::fprintf(stderr, "hy4_flash: --gpu-mode expects single, peer, or layer-split (got '%s')\n", gm);
            return 2;
        }
    }
    if (const char* ls = flag_value(argc, argv, "--layer-split")) {
        fo.layer_split_spec = ls;
        if (fo.gpu_mode == 0) fo.gpu_mode = 2;
    }
    if (fo.gpu_mode != 0) {
        // Layer-split (and passive peer pool when STRATA_HY4_FLASH_PEER_COMPUTE=0) disables single-GPU decode graphs;
        // active CUDA1 PeerDev keeps CUDA0's stream single-GPU and graph-safe.
        const char* pc = std::getenv("STRATA_HY4_FLASH_PEER_COMPUTE");
        const bool peer_compute_on = (fo.gpu_mode == 1) && (pc == nullptr || std::atoi(pc) != 0);
        if (!peer_compute_on) fo.decode_graphs = false;
        if (own::peer_device() < 0) {
            int n_dev = 0, primary = 0;
            if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev >= 2 && cudaGetDevice(&primary) == cudaSuccess) {
                const int peer = (primary == 0) ? 1 : 0;
                device_options_reset.armed = true;
                own::set_peer_device(peer);
                const char* pt_env = std::getenv("STRATA_HY4_FLASH_PEER_TIER");
                const bool use_peer_tier = (!pt_env || std::atoi(pt_env) != 0);
                own::set_peer_portable(!use_peer_tier);
                std::fprintf(stderr, "hy4_flash: --gpu-mode peer enabled (primary CUDA%d, peer CUDA%d, mode=%s)\n",
                             primary, peer, use_peer_tier ? "peer_tier" : "peer_dev");
            }
        }
    }
    if (const char* rp = flag_value(argc, argv, "--remote-peer")) {
        fo.remote_peer_spec = rp;
    }
    if (const char* sm = flag_value(argc, argv, "--ssd-mirror")) {
        fo.ssd_mirror_spec = sm;
    }
    fo.no_engram = has_flag(argc, argv, "--no-engram");
    if (!fo.no_engram) {
        if (const char* eg = flag_value(argc, argv, "--engram")) {
            fo.engram_path = eg;
        }
    }
    if (const char* pw = flag_value(argc, argv, "--pool-workers")) {
        const int n = std::atoi(pw);
        if (n <= 0) {
            std::fprintf(stderr, "hy4_flash: --pool-workers requires a positive integer\n");
            return 2;
        }
        fo.cpu_workers = n;
    }
    fo.resident_experts = has_flag(argc, argv, "--resident-experts");
    if (has_flag(argc, argv, "--expert-host") || std::getenv("STRATA_HY4_FLASH_EXPERT_HOST_GIB")) {
        std::fprintf(stderr, "hy4_flash: remove --expert-host / STRATA_HY4_FLASH_EXPERT_HOST_GIB; "
                             "use --resident-experts for GPU/RAM placement or omit it for full host preload\n");
        return 2;
    }
    if (!read_budget(argc, argv, "--expert-vram", "STRATA_HY4_FLASH_EXPERT_VRAM_GIB", fo.expert_vram_bytes)) {
        std::fprintf(stderr, "hy4_flash: --expert-vram requires finite nonnegative GiB; "
                             "positive budgets must be at least one byte\n");
        return 2;
    }
    const bool verify_shard2_flag = has_flag(argc, argv, "--verify-shard2");

    std::string guard, shape, resolved_engram;
    const bool explicit_engram = !fo.no_engram && !fo.engram_path.empty();
    Geometry g;
    try {
        const GgufModel model = GgufModel::open(path);
        const GgufFile& meta = model.meta();
        guard = check_architecture(meta);
        if (guard.empty()) {
            const TensorInfo* et = fo.no_engram ? nullptr : model.find("per_layer_token_embd.weight");
            std::unique_ptr<GgufFile> ext_engram;
            if (!fo.no_engram && (explicit_engram || et == nullptr)) {
                resolved_engram = resolve_engram_path(path, fo.engram_path);
                if (!resolved_engram.empty()) {
                    ext_engram = std::make_unique<GgufFile>(resolved_engram);
                    const TensorInfo* ext_t = ext_engram->find("per_layer_token_embd.weight");
                    if (explicit_engram && ext_t == nullptr) {
                        std::fprintf(stderr, "hy4_flash: --engram %s lacks per_layer_token_embd.weight\n",
                                     resolved_engram.c_str());
                        return 2;
                    }
                    if (ext_t != nullptr) et = ext_t;
                }
            }
            // 0: take the file's own context_length until the engine has a budget to size a limit from.
            const std::string err = read_geometry(meta, g, 0, et);
            if (!err.empty()) {
                print_status(path, guard, {});
                std::fprintf(stderr, "\nhy4_flash: %s: %s\n", path, err.c_str());
                return 2;
            }
            shape = describe(g);
            if (verify_shard2_flag && !fo.no_engram) {
                if (ext_engram) {
                    std::string verr;
                    if (!verify_engram_shard2(ext_engram->path(), true, verr)) {
                        std::fprintf(stderr, "\nhy4_flash: %s\n", verr.c_str());
                        return 2;
                    }
                } else if (et != nullptr) {
                    for (std::size_t si = 0; si < model.size(); ++si) {
                        const std::string& sp = model.shard(si).path();
                        if (sp.find("00002") != std::string::npos || (model.size() > 1 && si > 0)) {
                            std::string verr;
                            if (!verify_engram_shard2(sp, true, verr)) {
                                std::fprintf(stderr, "\nhy4_flash: %s\n", verr.c_str());
                                return 2;
                            }
                            break;
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hy4_flash: %s: %s\n", path, e.what());
        return 2;
    }

    print_status(path, guard, shape);
    if (fo.no_engram) {
        std::printf("  engram file    disabled (--no-engram)\n");
    } else if (!resolved_engram.empty()) {
        std::printf("  engram file    %s (%s)\n", resolved_engram.c_str(),
                    explicit_engram ? "--engram" : "auto sibling");
    }
    if (!guard.empty()) {
        std::fprintf(stderr, "\nhy4_flash: %s: %s\n", path, guard.c_str());
        return 2;
    }
    // Plan 3 V4 + W3: startup RAM x VRAM quant advisory and desktop VRAM hint.
    {
        HostMemory hm{};
        const double ram_gib = host_available_memory(hm) ? double(hm.available) / double(1ull << 30) : 0.0;
        std::size_t vf = 0, vt = 0;
        double vt_gib = 0.0, vf_gib = 0.0;
        if (own::mem_info(&vf, &vt) == cudaSuccess) {
            vt_gib = double(vt) / double(1ull << 30);
            vf_gib = double(vf) / double(1ull << 30);
        }
        const QuantRecommendation rec = recommend_hy41_quant(ram_gib, vt_gib, true);
        if (has_flag(argc, argv, "--recommend-quant")) {
            std::printf("  recommend      %s (mode=%s, tier=%s, ~%.1f GiB experts, ref KL=%.4f, top1=%.1f%%)\n"
                        "                 %s\n",
                        rec.quant_name, rec.mode, quality_tier_name(rec.tier), rec.expert_gib,
                        rec.ref_kl, rec.ref_top1_pct, rec.note);
            return 0;
        }
        log_startup_quant_advisory(ram_gib, vt_gib, vf_gib, 0.0);
    }
    const char* pw = flag_value(argc, argv, "--peer-worker");
    if (!pw) pw = flag_value(argc, argv, "--hy4-remote-peer-server");
    if (pw) {
        int worker_dev = has_flag(argc, argv, "--peer-worker-cpu") ? -1 : 0;
        if (const char* wd = flag_value(argc, argv, "--peer-worker-device")) {
            worker_dev = std::atoi(wd);
        }
        return run_peer_worker(path, g, pw, worker_dev);
    }

    // --pack DIR is optional: when omitted, the engine runs directly from the GGUF shards
    // (reading hy_v4_flash.engram.token_map straight from GGUF metadata with zero conversion).
    const char* pack_arg = flag_value(argc, argv, "--pack");
    const char* pack = pack_arg != nullptr ? pack_arg : "";
    std::string err;
    if (pack_arg != nullptr) {
        Loaded loaded;
        if (!load_pack(pack, path, g, loaded, err)) {
            std::fprintf(stderr, "\nhy4_flash: %s\n", err.c_str());
            return 2;
        }
        int64_t checked = 0;
        if (!verify_against_gguf(path, loaded, checked, err)) {
            std::fprintf(stderr, "\nhy4_flash: %s\n", err.c_str());
            return 2;
        }
        std::printf("  weights        arena %.2f GiB; %lld from the GGUF (%lld of them native projections); "
                    "%lld shapes verified\n",
                    (double) loaded.arena_bytes / (double) (1u << 30), (long long) loaded.shape_only,
                    (long long) loaded.native_served, (long long) checked);
        std::printf("  experts        layout read: %lld ordinals, block_base %lld\n",
                    (long long) cpu::expert_layout().n_layers,
                    (long long) cpu::expert_layout().block_base);
    } else {
        std::printf("  weights        direct GGUF mode (zero conversion, arch=%s, graphs=%s, gpu_mode=%s)\n",
                    arch_cfg.name, fo.decode_graphs ? "on" : "off",
                    fo.gpu_mode == 1 ? "peer" : fo.gpu_mode == 2 ? "layer-split" : "single");
    }

    // #520: Strictly opt-in residency-aware routing prior (`--route-prior <lambda>`, fallback `STRATA_ROUTE_PRIOR`, default 0.0 = OFF).
    {
        const char* rp_val = flag_value(argc, argv, "--route-prior");
        if (rp_val == nullptr) rp_val = std::getenv("STRATA_ROUTE_PRIOR");
        if (rp_val != nullptr && rp_val[0] != '\0') {
            char* end = nullptr;
            const float lam = std::strtof(rp_val, &end);
            if (end == rp_val || *end != '\0' || !std::isfinite(lam) || lam < 0.0f) {
                std::fprintf(stderr, "hy4_flash: --route-prior expects a finite nonnegative float (got '%s')\n", rp_val);
                return 2;
            }
            fo.route_prior_lambda = lam;
        }
        if (fo.route_prior_lambda > 0.0f) {
            std::printf("  route_prior    %.3f (opt-in VRAM residency bias, unbiased weights)\n",
                        (double) fo.route_prior_lambda);
        }
    }
    if (const char* ep = flag_value(argc, argv, "--expert-profile")) {
        fo.expert_profile_path = ep;
        std::printf("  expert_profile %s (Zipf STRP warm-heat prior)\n", ep);
    }
    if (const char* em = flag_value(argc, argv, "--expert-mask")) {
        fo.expert_mask_path = em;
        std::printf("  expert_mask    %s (opt-in non-destructive MoE mask)\n", em);
    }
    if (const char* es = flag_value(argc, argv, "--expert-stats-out")) {
        fo.expert_stats_out_path = es;
        std::printf("  expert_stats   %s (opt-in router profiler output)\n", es);
    }
    fo.lm_head_bf16 = has_flag(argc, argv, "--lm-head-bf16");

    // Automatic whole-PC VRAM expert budget when --expert-vram is omitted (zero env vars).
    // Pass total free VRAM here and let open_tier size the pool AFTER KV cache and drafter
    // allocations, using exact unloaded dense bytes + safe prefill/graph headroom.
    if (fo.expert_vram_bytes == 0) {
        std::size_t free_vram = 0, total_vram = 0;
        if (own::mem_info(&free_vram, &total_vram) == cudaSuccess && total_vram > (6ull << 30)) {
            fo.expert_vram_bytes = total_vram;
        }
        HostMemory hm{};
        const uint64_t avail_ram = host_available_memory(hm) ? hm.available : 0;
        // On hosts with < 100 GiB free RAM, split GPU+RAM residency avoids double-storing experts.
        if (!has_flag(argc, argv, "--no-resident-experts") && avail_ram > 0 && avail_ram < (100ull << 30)) {
            fo.resident_experts = true;
        }
    }

    // Run a forward pass when input tokens are supplied.
    const bool serving = has_flag(argc, argv, "--serve");
    if (has_flag(argc, argv, "--mtp") && !serving) {
        std::fprintf(stderr,"hy4-flash MTP currently uses --serve; launch it with strata.py launch --mtp on\n");
        return 2;
    }
    const char* tok_arg = flag_value(argc, argv, "--tokens");
    // Accept token IDs from a file for prompts longer than the command-line limit.
    std::string tok_file_text;
    if (const char* tf = flag_value(argc, argv, "--tokens-file")) {
        std::FILE* f = std::fopen(tf, "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "hy4_flash: --tokens-file %s: cannot open\n", tf);
            return 2;
        }
        char buf[65536];
        std::size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) tok_file_text.append(buf, n);
        std::fclose(f);
        if (tok_arg != nullptr)
            std::fprintf(stderr, "hy4_flash: --tokens-file overrides --tokens\n");
        tok_arg = tok_file_text.c_str();
    }
    if (tok_arg == nullptr && !serving) {
        std::fprintf(stderr, "\nhy4_flash: the weights load. Add --tokens a,b,c (or --tokens-file FILE, which\n"
                             "         a long context needs: argv cannot hold 32k ids) for a prefill.\n");
        return 2;
    }
    std::vector<int32_t> tokens;
    for (const char* p = tok_arg == nullptr ? "" : tok_arg; *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        tokens.push_back((int32_t) v);
        p = *end == ',' ? end + 1 : end;
    }
    if (tokens.empty() && !serving) {
        std::fprintf(stderr, "\nhy4_flash: --tokens needs a comma-separated list of ids\n");
        return 2;
    }

    int max_new = 1;
    if (const char* v = flag_value(argc, argv, "--max-new")) max_new = std::atoi(v);
    if (max_new < 1) max_new = 1;
    const int64_t vocab = g.vocab_size;
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;
    int n_moe = 0;
    for (int i = 0; i < n_blocks; ++i)
        if (g.layers[(std::size_t) i].expert_ordinal >= 0) ++n_moe;

    // Keep the latent KV cache across calls to continue the same sequence.
    int reserve = (int) tokens.size() + max_new;
    if (serving) reserve = std::max(reserve, 4096);
    if (const char* v = flag_value(argc, argv, "--context")) reserve = std::max(reserve, std::max(64, std::atoi(v)));
    if (const char* e = std::getenv("HY4_FLASH_DIRECT_CONTEXT")) reserve = std::max(reserve, std::atoi(e));
    std::vector<uint8_t> sliding_mask((std::size_t) n_blocks, 0);
    int n_swa_blocks = 0;
    for (int i = 0; i < n_blocks; ++i) {
        if (g.layers[(std::size_t) i].attention == Attention::Sliding) {
            sliding_mask[(std::size_t) i] = 1;
            ++n_swa_blocks;
        }
    }
    int kv_fmt = kv_cache_format_default();
    if (const char* kv_arg = flag_value(argc, argv, "--kv")) {
        if (!kv_cache_parse_format(kv_arg, kv_fmt)) {
            std::fprintf(stderr, "\nhy4_flash: --kv %s is not q8_0, q5_0, q4_0, nvfp4, fp8, f16 or f32\n", kv_arg);
            return 2;
        }
        if (strict_serve) requested.kv = serve_kv_format(kv_fmt);
    }
    const char* el_env = std::getenv("STRATA_HY4_FLASH_ELASTIC");
    const bool explicit_no_elastic = has_flag(argc, argv, "--no-elastic") || (el_env != nullptr && std::atoi(el_env) == 0);
    const bool explicit_elastic = has_flag(argc, argv, "--elastic") || (el_env != nullptr && std::atoi(el_env) != 0);
    bool elastic_kv = explicit_elastic;
    int kv_resident_cells = 0;
    if (const char* kr = flag_value(argc, argv, "--kv-resident")) {
        kv_resident_cells = std::atoi(kr);
        if (kv_resident_cells < 0) {
            std::fprintf(stderr, "\nhy4_flash: --kv-resident requires a nonnegative cell count\n");
            return 2;
        }
    } else if (const char* kre = std::getenv("STRATA_HY4_FLASH_KV_RESIDENT")) {
        kv_resident_cells = std::max(0, std::atoi(kre));
    }
    // Auto-select Q8_0 KV cache (saves 41.7% KV VRAM while keeping 100% lossless DFly2.1 support)
    // when the user did not pin --kv / STRATA_HY4_FLASH_KV and F16 KV would crowd out the dense trunk or
    // exceed one third of total VRAM (e.g. 128K on 11-12 GB GPUs, 1M context on 32 GB GPUs).
    if (kv_fmt == kKvF16 && flag_value(argc, argv, "--kv") == nullptr &&
        std::getenv("STRATA_HY4_FLASH_KV") == nullptr &&
        std::getenv("STRATA_HY4_FLASH_KV_F32") == nullptr) {
        std::size_t vfree = 0, vtotal = 0;
        if (own::mem_info(&vfree, &vtotal) == cudaSuccess && vtotal > 0) {
            const std::size_t f16_kv = kv_cache_bytes_swa(n_blocks, n_swa_blocks, g.sliding_window,
                                                          g.kv_lora_rank, g.rope_dim, reserve, kKvF16);
            const std::size_t sparse_blocks = (std::size_t) std::max(0, n_blocks - n_swa_blocks);
            const std::size_t idx_est = g.idx_kpool > 0
                ? sparse_blocks * (std::size_t) g.idx_key_dim * 4 *
                      ((std::size_t) (reserve + g.idx_kpool - 1) / (std::size_t) g.idx_kpool + 1 + 2 * (std::size_t) g.idx_kpool)
                : 0;
            constexpr std::size_t kDenseFloor = std::size_t(10800) << 20;
            const bool tight_long_ctx = (vtotal <= (std::size_t(18) << 30) && reserve >= 65536);
            if (f16_kv + idx_est + kDenseFloor > vfree || f16_kv > vtotal / 3 || tight_long_ctx) {
                kv_fmt = kKvQ8;
                std::fprintf(stderr,
                             "HY4_FLASH_KV_AUTO selected Q8_0 (F16 KV %.1f MiB + idx %.1f MiB vs %.1f MiB free / %.1f MiB total)\n",
                             f16_kv / 1048576.0, idx_est / 1048576.0, vfree / 1048576.0, vtotal / 1048576.0);
            }
        }
    }
    bool kv_ssd_spill = false;
    std::string kv_ssd_dir;
    if (const char* sd = flag_value(argc, argv, "--kv-ssd-spill")) {
        kv_ssd_spill = true;
        kv_ssd_dir = sd;
    } else if (has_flag(argc, argv, "--kv-ssd-spill")) {
        kv_ssd_spill = true;
    } else if (const char* se = std::getenv("STRATA_HY4_FLASH_KV_SSD_SPILL")) {
        kv_ssd_spill = (std::atoi(se) != 0);
    }
    if (kv_ssd_spill && kv_resident_cells == 0) {
        kv_resident_cells = std::min(reserve, 4096);
    }
    // Auto-engage --kv-resident (and E12 DSA cold-KV SSD spill on <=16-24 GB RAM PCs) on tight VRAM at 128K-1M ctx.
    if (kv_resident_cells == 0 && reserve >= 131072 &&
        flag_value(argc, argv, "--kv-resident") == nullptr &&
        std::getenv("STRATA_HY4_FLASH_KV_RESIDENT") == nullptr) {
        std::size_t vfree = 0, vtotal = 0;
        if (own::mem_info(&vfree, &vtotal) == cudaSuccess && vtotal > 0) {
            cudaDeviceProp prop{};
            const bool integrated = (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.integrated != 0);
            const KvResidentDecision rp = kv_resident_plan(
                double(vtotal) / (1024.0 * 1024.0 * 1024.0),
                double(vfree) / (1024.0 * 1024.0 * 1024.0),
                reserve, n_blocks - n_swa_blocks, g.kv_lora_rank, g.rope_dim, kv_fmt,
                integrated, kv_resident_cells, explicit_elastic);
            if (rp.enabled && rp.resident_cells > 0) {
                kv_resident_cells = rp.resident_cells;
                if (rp.ssd_spill) kv_ssd_spill = true;
                std::fprintf(stderr,
                             "HY4_FLASH_KV_RESIDENT_AUTO engaged resident_cells=%d/%d (vram=%.1f MiB, full_kv=%.1f MiB, ssd_spill=%d, reason=%s)\n",
                             rp.resident_cells, reserve,
                             rp.vram_res_bytes / 1048576.0, rp.full_host_bytes / 1048576.0,
                             rp.ssd_spill ? 1 : 0, rp.reason);
            }
        }
    } else if (kv_resident_cells > 0 && !kv_ssd_spill) {
        const KvResidentDecision rp = kv_resident_plan(
            0.0, 0.0, reserve, n_blocks - n_swa_blocks, g.kv_lora_rank, g.rope_dim, kv_fmt,
            false, kv_resident_cells, explicit_elastic);
        if (rp.ssd_spill) kv_ssd_spill = true;
    }
    // C7: C++ Default-ON Elastic VMM (16K->32K->64K->131K staircase, 0 base-pointer invalidation)
    // on VMM-capable discrete GPUs whenever --kv-resident is not active and reserve >= 8192!
    if (!elastic_kv && !explicit_no_elastic && kv_resident_cells == 0 && reserve >= 8192) {
        std::size_t vfree = 0, vtotal = 0;
        cudaDeviceProp prop{};
        const bool integrated = (cudaGetDeviceProperties(&prop, own::engine_device()) == cudaSuccess && prop.integrated != 0);
        if (!integrated && own::mem_info(&vfree, &vtotal) == cudaSuccess && vtotal > 0) {
            const auto vcaps = vmm_kv::probe_vmm_caps(own::engine_device());
            if (vcaps.vmm_supported && vcaps.min_granularity > 0) {
                elastic_kv = true;
                const int init_t = (vtotal <= (std::size_t(9) << 30)) ? 4096 : std::min(reserve, vmm_kv::kElasticStep16K);
                const auto bp = vmm_kv::plan_elastic_kv_budget(vtotal, kv_fmt, reserve, init_t, true, true);
                std::fprintf(stderr,
                             "HY4_FLASH_C7_BUDGET vram_gib=%.1f init_tok=%d max_tok=%d reclaimed_mib=%.1f hot_iq2=%d fits_standalone=%d\n",
                             double(vtotal) / 1073741824.0, init_t, reserve,
                             double(bp.reclaimed_kv_bytes) / 1048576.0, bp.hot_iq2_xxs_experts,
                             bp.fits_standalone ? 1 : 0);
            }
        }
    }
    KvCache cache;
    if (!kv_cache_init_swa(cache, n_blocks, g.kv_lora_rank, g.rope_dim, reserve, kv_fmt,
                           sliding_mask, g.sliding_window, err, elastic_kv, kv_resident_cells,
                           kv_ssd_spill, kv_ssd_dir)) {
        std::fprintf(stderr, "\nhy4_flash: %s\n", err.c_str());
        return 2;
    }
    const int cfmt = kv_format(cache);
    std::printf("  kv cache       %d positions x %d blocks (%d SWA ring + %d sparse) x %d latent = %.1f MiB (%s%s)%s%s\n",
                reserve, n_blocks, cache.has_rings() ? n_swa_blocks : 0,
                cache.has_rings() ? (n_blocks - n_swa_blocks) : n_blocks, g.kv_lora_rank + g.rope_dim,
                (double) kv_cache_bytes_swa(n_blocks, cache.has_rings() ? n_swa_blocks : 0, g.sliding_window,
                                            g.kv_lora_rank, g.rope_dim, reserve, cfmt) /
                    (1024.0 * 1024.0),
                kv_format_name(cfmt),
                (cfmt == kKvQ8 || cfmt == kKvQ5 || cfmt == kKvQ4 || cfmt == kKvNvfp4) ? " latent, F16 rope" : "",
                cache.elastic ? " [elastic VMM]" : "",
                cache.resident_streaming ? (" [resident " + std::to_string(cache.resident_cells) + " cells + pinned host]").c_str() : "");


    // Optionally log selected expert IDs (top-16, Plan 3 Y1 top-32 with scores, and Y1 early next-layer forecast).
    struct RouteDump { std::FILE* f; std::FILE* f32; std::FILE* fearly; int step; };
    static RouteDump rd{nullptr, nullptr, nullptr, 0};
    if (const char* p = std::getenv("HY4_FLASH_ROUTING_DUMP")) {
        rd.f = std::fopen(p, "w");
        if (rd.f == nullptr) { std::fprintf(stderr, "\nhy4_flash: cannot write %s\n", p); return 2; }
        fo.on_routing = [](int block, const int32_t* ids, void*) {
            int host[64];
            const int k = 16;
            if (cudaMemcpy(host, ids, (std::size_t) k * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
            std::fprintf(rd.f, "%d %d", rd.step, block);
            for (int i = 0; i < k; ++i) std::fprintf(rd.f, " %d", host[i]);
            std::fputc('\n', rd.f);
        };
    }
    if (const char* p = std::getenv("HY4_FLASH_ROUTING_TOP32")) {
        rd.f32 = std::fopen(p, "w");
        if (rd.f32 == nullptr) { std::fprintf(stderr, "\nhy4_flash: cannot write %s\n", p); return 2; }
        fo.on_routing_top32 = [](int block, const int32_t* ids32, const float* scores32, void*) {
            int32_t h_ids[32];
            float h_sc[32];
            if (cudaMemcpy(h_ids, ids32, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_sc, scores32, 32 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return;
            std::fprintf(rd.f32, "%d %d", rd.step, block);
            for (int i = 0; i < 32; ++i) std::fprintf(rd.f32, " %d:%.6f", h_ids[i], (double)h_sc[i]);
            std::fputc('\n', rd.f32);
        };
    }
    if (const char* p = std::getenv("HY4_FLASH_EARLY_ROUTING_DUMP")) {
        rd.fearly = std::fopen(p, "w");
        if (rd.fearly == nullptr) { std::fprintf(stderr, "\nhy4_flash: cannot write %s\n", p); return 2; }
        fo.on_early_routing = [](int block, int next_block, const int32_t* ids16, void*) {
            int32_t h_ids[16];
            if (cudaMemcpy(h_ids, ids16, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return;
            std::fprintf(rd.fearly, "%d %d %d", rd.step, block, next_block);
            for (int i = 0; i < 16; ++i) std::fprintf(rd.fearly, " %d", h_ids[i]);
            std::fputc('\n', rd.fearly);
        };
    }
    if (const char* v = std::getenv("STRATA_POISON_SCRATCH")) fo.poison_scratch = std::atoi(v) != 0;
    fo.cache = &cache;
    // Held here, not inside the pass, so it survives from one decode step to the next - which is the whole
    // of what it buys. The first step fills it; every step after reads it.
    DenseResidency dense;
    fo.dense = &dense;
    // ---- THE SAMPLER. Greedy by default, which is exactly what this engine did before it existed.
    SamplerConfig sc{};
    {
        std::string serr;
        if (!sampler_config_from_args(argc, argv, sc, serr)) {
            std::fprintf(stderr, "hy4_flash: %s\n", serr.c_str());
            return 2;
        }
    }
    Sampler sampler(sc);
    std::printf("  sampler        %s\n", sampler_describe(sc).c_str());

    // Resolve stop tokens from model metadata and command-line overrides.
    std::vector<int32_t> stop_ids = g.stop_tokens;
    if (has_flag(argc, argv, "--ignore-eos")) stop_ids.clear();
    if (const char* v = flag_value(argc, argv, "--stop-ids")) {
        stop_ids.clear();
        for (const char* p = v; *p != '\0';) {
            char* end = nullptr;
            const long id = std::strtol(p, &end, 10);
            if (end == p) break;
            if (id >= 0) stop_ids.push_back((int32_t) id);
            p = (*end == ',') ? end + 1 : end;
        }
    }
    const auto is_stop = [&stop_ids](int64_t id) {
        for (int32_t s : stop_ids)
            if ((int64_t) s == id) return true;
        return false;
    };
    if (stop_ids.empty()) {
        std::printf("  stop           none - generation runs to --max-new whatever the model says\n");
    } else {
        std::printf("  stop           ");
        for (std::size_t i = 0; i < stop_ids.size(); ++i)
            std::printf("%s%d", i == 0 ? "" : ", ", stop_ids[i]);
        std::printf(" (from the file's tokenizer metadata)\n");
    }
    // Reserve VRAM for companion DFly2.1 drafter weights + capture buffers before prepare_experts()
    // sizes the expert tier, preventing tight 11-12 GB cards from starving layer-major staging or
    // OOMing at 128K when DFly loads afterwards. Cleared once DFly is loaded in --serve mode.
    const auto is_dfly_draft = [](const char* dk) {
        return dk != nullptr && (std::strcmp(dk, "dfly") == 0 || std::strcmp(dk, "dfly2") == 0 ||
                                 std::strcmp(dk, "dfly21") == 0 || std::strcmp(dk, "dfly2.1") == 0 ||
                                 std::strcmp(dk, "dfly+suffix") == 0);
    };
    if (const char* dk = flag_value(argc, argv, "--draft"); is_dfly_draft(dk)) {
        const char* dm = flag_value(argc, argv, "--draft-model");
        const char* dmax = flag_value(argc, argv, "--draft-max");
        if (!dmax) dmax = flag_value(argc, argv, "--draft-tokens");
        const bool draft_enabled = dm != nullptr && (dmax == nullptr || std::atoi(dmax) != 0);
        if (draft_enabled) {
            std::ifstream df(dm, std::ios::binary | std::ios::ate);
            const std::streamoff sz = df ? static_cast<std::streamoff>(df.tellg()) : std::streamoff(0);
            const std::size_t wbytes = sz > 0
                ? dfly_slim::estimate_vram_bytes((std::size_t) sz, dfly_slim::slim_enabled_default())
                : (512ull << 20);
            const std::size_t draft_pad = (reserve >= 32768) ? (448ull << 20) : (192ull << 20);
            fo.draft_vram_reserve = wbytes + draft_pad;
        }
    }

    // Measure teacher-forced NLL using the previous row's logits for each target token.
    {
        const auto start = std::chrono::steady_clock::now();
        if (serving) {
            std::printf("INFO experts=%lld\n", (long long)n_moe * g.n_experts);
            fo.on_expert_tier = [](int slots, std::size_t bytes) {
                std::printf("INFO expert_slots=%d expert_cache_mib=%zu\n", slots, bytes >> 20);
                std::fflush(stdout);
            };
            // Full-host mode allocates its GPU tier on the first forward.
            if (!fo.resident_experts) fo.on_expert_tier(0, 0);
        }
        if (!prepare_experts(path, g, fo, err)) {
            std::fprintf(stderr, "hy4_flash: expert residency initialization: %s\n", err.c_str());
            return 2;
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::fprintf(stderr, "HY4_FLASH_EXPERT_HOST init_ms=%.1f\n", elapsed.count() * 1000);
    }
    if (const char* output = flag_value(argc, argv, "--dump-logits")) {
        const char* value = flag_value(argc, argv, "--prefix-tokens");
        size_t prefix = 0;
        if (value) {
            const char* end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, prefix);
            if (parsed.ec != std::errc{} || parsed.ptr != end) prefix = 0;
        }
        if (!prefix || prefix >= tokens.size()) {
            std::fprintf(stderr, "--dump-logits requires --prefix-tokens in [1, token count - 1]\n");
            return 2;
        }
        std::ofstream rows(output, std::ios::binary);
        if (!rows) {
            std::fprintf(stderr, "cannot open %s for writing logits\n", output);
            return 2;
        }
        fo.history = &tokens;
        fo.want_logits = fo.logits_last_only = true;
        for (size_t at = 0; at < tokens.size() - 1;) {
            const size_t take = at == 0 ? prefix : 1;
            const std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + take);
            std::vector<float> logits;
            if (!forward_prefill(path, g, pack, part, logits, err, fo) || logits.size() != size_t(vocab)) {
                std::fprintf(stderr, "--dump-logits failed at token %zu: %s\n", at, err.c_str());
                return 2;
            }
            if (!rows.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float))) {
                std::fprintf(stderr, "cannot write logits to %s\n", output);
                return 2;
            }
            at += take;
        }
        rows.close();
        return rows ? 0 : 2;
    }
    if (has_flag(argc, argv, "--ppl")) {
        const int c = prefill_chunk_max();
        std::printf("  ppl            teacher-forced NLL over %zu tokens, chunks of %d\n", tokens.size(), c);
        std::fflush(stdout);
        double nll = 0.0;
        long scored = 0;
        double chunk_nll = 0.0;
        long chunk_scored = 0;
        std::size_t at = 0;
        while (at < tokens.size()) {
            const std::size_t take = std::min((std::size_t) c, tokens.size() - at);
            const std::vector<int32_t> part(tokens.begin() + (long) at, tokens.begin() + (long) (at + take));
            std::vector<float> lg;
            std::string perr;
            ForwardOptions co = fo;
            co.history = &tokens;
            co.want_logits = true;
            co.logits_last_only = false;
            if (!forward_prefill(path, g, pack, part, lg, perr, co)) {
                std::fprintf(stderr, "hy4_flash: --ppl at token %zu: %s\n", at, perr.c_str());
                return 2;
            }
            if (lg.size() < take * (std::size_t) vocab) {
                std::fprintf(stderr, "hy4_flash: --ppl needs every row's logits; got %zu of %zu floats\n",
                             lg.size(), take * (std::size_t) vocab);
                return 2;
            }
            for (std::size_t i = 0; i < take; ++i) {
                const std::size_t next = at + i + 1;
                if (next >= tokens.size()) break;   // the last token has nothing to predict
                const float* row = lg.data() + i * (std::size_t) vocab;
                double mx = row[0];
                for (int64_t v = 1; v < vocab; ++v) mx = row[v] > mx ? row[v] : mx;
                double sum = 0.0;
                for (int64_t v = 0; v < vocab; ++v) sum += std::exp((double) row[v] - mx);
                nll += -((double) row[tokens[next]] - mx - std::log(sum));
                ++scored;
            }
            at += take;
            // Report per-chunk NLL separately from the running mean.
            std::printf("                 %zu/%zu, chunk NLL %.6f, running NLL %.6f\n", at, tokens.size(),
                        scored > chunk_scored ? (nll - chunk_nll) / (double) (scored - chunk_scored) : 0.0,
                        scored > 0 ? nll / (double) scored : 0.0);
            chunk_nll = nll;
            chunk_scored = scored;
            std::fflush(stdout);
        }
        if (scored == 0) {
            std::fprintf(stderr, "hy4_flash: --ppl scored nothing; --tokens needs at least two ids\n");
            return 2;
        }
        std::printf("NLL %.6f PPL %.6f over %ld positions\n", nll / (double) scored,
                    std::exp(nll / (double) scored), scored);
        return 0;
    }

    // ---- `--dfly-check DRAFT.gguf`: the drafter on a real prefix (see `dfly_check` above). Opt-in; returns.
    if (const char* dp = flag_value(argc, argv, "--dfly-check"))
        return dfly_check(argc, argv, dp, path, g, pack, tokens, fo, dense, cache, reserve);

    // Compare a W-token verify pass against teacher-forced single-token decode. Rewind
    // to the same indexer group boundary for each repetition and rotate widths to limit
    // ordering effects. Verify timing includes the copy of all logits rows to the host.
    if (const char* vb = flag_value(argc, argv, "--verify-bench")) {
        std::vector<int> widths;
        for (const char* p = vb; *p != '\0';) {
            char* end = nullptr;
            const long w = std::strtol(p, &end, 10);
            if (end == p) break;
            if (w >= 1 && w <= kGemmT) widths.push_back((int) w);
            p = *end == ',' ? end + 1 : end;
        }
        if (widths.empty()) {
            std::fprintf(stderr, "hy4_flash: --verify-bench needs widths in 1..%d, e.g. 1,2,3,4,5,8\n", kGemmT);
            return 2;
        }
        int reps = 24;
        if (const char* v = flag_value(argc, argv, "--verify-reps")) reps = std::max(1, std::atoi(v));
        const int ar_steps = 48, ar_warm = 8;
        const int max_w = *std::max_element(widths.begin(), widths.end());
        const int kp = g.idx_kpool > 0 ? g.idx_kpool : 1;
        const int need_after = std::max(max_w, ar_warm + ar_steps);
        int depth = ((int) tokens.size() - need_after) / kp * kp;
        if (const char* v = flag_value(argc, argv, "--verify-depth")) depth = std::atoi(v) / kp * kp;
        if (depth < kp || depth + need_after > (int) tokens.size() || depth + need_after > reserve) {
            std::fprintf(stderr,
                         "hy4_flash: --verify-bench needs --tokens of at least depth + %d ids and a cache of as many "
                         "positions (depth %d, %zu ids, %d reserved)\n",
                         need_after, depth, tokens.size(), reserve);
            return 2;
        }
        const auto run = [&](int at, int n, bool want, std::vector<float>& out) -> bool {
            const std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
            ForwardOptions co = fo;
            co.history = &tokens;
            co.want_logits = want;
            co.logits_last_only = false;
            if (!forward_prefill(path, g, pack, part, out, err, co)) {
                std::fprintf(stderr, "\nhy4_flash: --verify-bench at %d (+%d): %s\n", at, n, err.c_str());
                return false;
            }
            return true;
        };
        const auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const auto summary = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            const std::size_t n = v.size();
            struct S { double p10, med, p90; };
            return S{v[n / 10], v[n / 2], v[std::min(n - 1, n * 9 / 10)]};
        };
        const int chunk = prefill_chunk_max();
        std::vector<float> lg;
        cache.len = 0;
        // Check actual residency after the first prefill chunk allocates the tier. Partial
        // residency changes the expert execution paths and requires explicit opt-in for
        // this benchmark. Report residency alongside the measurements.
        const bool allow_partial = has_flag(argc, argv, "--verify-allow-partial");
        bool resident = false;
        for (int at = 0; at < depth; at += chunk) {
            if (!run(at, std::min(chunk, depth - at), false, lg)) return 2;
            if (at != 0) continue;
            resident = dense_experts_complete(dense);
            if (!resident && !allow_partial) {
                std::size_t vfree = 0, vtotal = 0;
                own::mem_info(&vfree, &vtotal);
                std::fprintf(stderr,
                             "\nhy4_flash: --verify-bench needs the expert tier COMPLETE and it is not "
                             "(%zu MiB free of %zu). The tier is filled from the VRAM free at the first "
                             "pass, so raise --expert-vram, or wait for the card: with a partial tier the "
                             "prompt and decode take other expert paths than a W-token verify can, and "
                             "both the cost ratio and the row comparison stop answering what they say "
                             "they do. Pass --verify-allow-partial to measure that configuration on "
                             "purpose.\n",
                             vfree >> 20, vtotal >> 20);
                return 2;
            }
        }

        // Reject a verification width if its target logits fail the exactness check.
        if (has_flag(argc, argv, "--verify-require-exact")) {
            if (!resident) {
                std::fprintf(stderr, "hy4_flash: --verify-require-exact needs the expert tier COMPLETE\n");
                return 2;
            }
            if (kv_format(cache) == kKvF32) { std::fprintf(stderr, "hy4_flash: --verify-require-exact needs F16 or Q8_0 KV\n"); return 2; }
            std::vector<int> offs{0, 1, 2, 3};
            if (const char* v = flag_value(argc, argv, "--verify-offsets")) {
                offs.clear();
                for (const char* q = v; *q != '\0';) {
                    char* end = nullptr;
                    const long o = std::strtol(q, &end, 10);
                    if (end == q) break;
                    if (o >= 0 && o < 64) offs.push_back((int) o);
                    q = *end == ',' ? end + 1 : end;
                }
            }
            const int n_blk = (int) g.layers.size() - g.n_mtp_blocks;
            DflyCapture cap;
            for (int b = 0; b < n_blk; ++b)
                if (g.layers[(std::size_t) b].attention != Attention::Sliding) cap.sel_blocks.push_back(b);
            std::string e2;
            if (!cap.init(g, DflyDrafter::kMaxK + 1, e2)) { std::fprintf(stderr, "hy4_flash: %s\n", e2.c_str()); return 2; }
            struct RowCap { std::vector<unsigned char> logits, hidden, sel; };
            const auto finite = [](const std::vector<unsigned char>& v) {
                const float* f = (const float*) v.data();
                for (std::size_t i = 0; i < v.size() / 4; ++i) if (!std::isfinite(f[i])) return false;
                return true;
            };
            const auto grab = [&](int at, int n, bool exact, std::vector<RowCap>& rows) -> bool {
                const std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
                ForwardOptions co = fo;
                co.history = &tokens;
                co.want_logits = true;
                co.logits_last_only = false;
                co.dfly = &cap;
                cap.mode = DflyCapture::Mode::verify_window;
                co.exact_columns = exact && !has_flag(argc, argv, "--verify-negative-control");
                std::vector<float> lg;
                if (!forward_prefill(path, g, pack, part, lg, err, co) || !cap.valid) {
                    std::fprintf(stderr, "\nhy4_flash: --verify-require-exact at %d (+%d): %s\n", at, n, err.c_str());
                    return false;
                }
                for (int r = 0; r < n; ++r) {
                    RowCap rc;
                    rc.logits.assign((const unsigned char*) (lg.data() + (std::size_t) r * vocab),
                                     (const unsigned char*) (lg.data() + (std::size_t) (r + 1) * vocab));
                    rc.hidden.resize((std::size_t) g.hidden_dim * 4);
                    cudaMemcpy(rc.hidden.data(), (const float*) cap.hidden + (std::size_t) r * g.hidden_dim,
                               rc.hidden.size(), cudaMemcpyDeviceToHost);
                    if (cap.engaged)
                        for (std::size_t i = 0; i < cap.sel.size(); ++i) {
                            std::vector<unsigned char> t((std::size_t) cap.n_sel * 4);
                            cudaMemcpy(t.data(), (const int32_t*) cap.sel[i] + (std::size_t) r * cap.n_sel, t.size(),
                                       cudaMemcpyDeviceToHost);
                            rc.sel.insert(rc.sel.end(), t.begin(), t.end());
                        }
                    rows.push_back(std::move(rc));
                }
                return true;
            };
            const auto kv_raw = [&](int lo, int hi) {
                std::vector<unsigned char> v;
                for (std::size_t b = 0; b < cache.kv_cmpr.size(); ++b)
                    for (int part = 0; part < 2; ++part) {
                        const auto row_bytes = part == 0 ? kv_cache_lat_row_bytes(cache.kv_lora, kv_format(cache))
                                             : kv_cache_pe_row_bytes(cache.n_rot, kv_format(cache));
                        const std::size_t bytes = (std::size_t) (hi - lo) * row_bytes;
                        const std::size_t at = v.size();
                        v.resize(at + bytes);
                        const unsigned char* base = (const unsigned char*) (part == 0 ? cache.kv_cmpr[b] : cache.k_pe[b]);
                        cudaMemcpy(v.data() + at, base + (std::size_t) lo * row_bytes, bytes, cudaMemcpyDeviceToHost);
                    }
                return v;
            };
            const auto snap = [&](std::vector<unsigned char>& out) {
                std::string e3;
                if (!dfly_indexer_snapshot(dense, out, e3)) { std::fprintf(stderr, "hy4_flash: %s\n", e3.c_str()); return false; }
                return true;
            };
            long fails = 0, checks = 0;
            const auto check = [&](bool ok, const char* what, int w, int o, int m) {
                ++checks;
                if (!ok) { ++fails; std::printf("VX_FAIL %s W=%d offset=%d m=%d\n", what, w, o, m); }
            };
            std::printf("VX_CONF depth=%d graphs=eligible(exact-candidate) multi_exact=%d experts_resident=1 sel_blocks=%zu\n", depth,
                        own::mmvq_multi_exact() ? 1 : 0, cap.sel_blocks.size());
            std::vector<RowCap> sink;
            for (int W2 : widths) {
                if (W2 < 1 || W2 > DflyDrafter::kMaxK + 1) continue;
                for (int o : offs) {
                    const int at0 = depth + o;
                    if (at0 + W2 > (int) tokens.size() || at0 + W2 > reserve) continue;
                    // A window that straddles the engaged boundary must be REFUSED by the pass, not run.
                    if (indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, at0, 1).engaged !=
                        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, at0, W2).engaged) {
                        std::vector<RowCap> none;
                        cache.len = at0;
                        const bool ran = grab(at0, W2, true, none);
                        check(!ran, "boundary-not-refused", W2, o, -1);
                        std::printf("VX W=%d offset=%d refused-at-boundary\n", W2, o);
                        cache.len = depth;
                        continue;
                    }
                    const auto start = [&]() -> bool {
                        // The indexer rewinds lazily, inside the next pass, so a snapshot taken right after
                        // `cache.len = depth` would still hold the previous run's counters. Re-feed the last
                        // aligned group as decode steps so the state is settled and the same for every run.
                        cache.len = depth - kp;
                        for (int j = -kp; j < o; ++j) { sink.clear(); if (!grab(depth + j, 1, false, sink)) return false; }
                        return true;
                    };
                    // reference: W decode steps, the indexer state after each
                    std::vector<RowCap> ra;
                    std::vector<std::vector<unsigned char>> rs((std::size_t) W2 + 1);
                    if (!start() || !snap(rs[0])) return 2;
                    for (int j = 0; j < W2; ++j)
                        if (!grab(at0 + j, 1, false, ra) || !snap(rs[(std::size_t) j + 1])) return 2;
                    const auto ref_kv = kv_raw(depth, at0 + W2);
                    // candidate: one exact pass
                    std::vector<RowCap> rc;
                    std::vector<unsigned char> cs;
                    if (!start() || !grab(at0, W2, true, rc) || !snap(cs)) return 2;
                    for (int j = 0; j < W2; ++j) {
                        check(finite(rc[(std::size_t) j].logits) && finite(ra[(std::size_t) j].logits) &&
                                  rc[(std::size_t) j].logits == ra[(std::size_t) j].logits, "logits", W2, o, j);
                        check(finite(rc[(std::size_t) j].hidden) && rc[(std::size_t) j].hidden == ra[(std::size_t) j].hidden,
                              "hidden", W2, o, j);
                        check(rc[(std::size_t) j].sel == ra[(std::size_t) j].sel, "selection", W2, o, j);
                    }
                    check(kv_raw(depth, at0 + W2) == ref_kv, "kv", W2, o, -1);
                    check(cs == rs[(std::size_t) W2], "indexer", W2, o, -1);
                    // window rewind at every accepted length, then one more decode step from there
                    for (int m = 0; m <= W2; ++m) {
                        rc.clear();
                        std::string e4;
                        if (!start() || !grab(at0, W2, true, rc)) return 2;
                        if (!dfly_rewind(dense, cache, cap, at0 + m, e4)) {
                            check(false, "rewind-call", W2, o, m);
                            std::printf("VX_ERR %s\n", e4.c_str());
                            continue;
                        }
                        std::vector<unsigned char> after;
                        if (!snap(after)) return 2;
                        check(after == rs[(std::size_t) m] && cache.len == at0 + m, "rewind-state", W2, o, m);
                        if (m < W2) {
                            sink.clear();
                            if (!grab(at0 + m, 1, false, sink)) return 2;
                            check(sink[0].logits == ra[(std::size_t) m].logits && sink[0].hidden == ra[(std::size_t) m].hidden,
                                  "rewind-continue", W2, o, m);
                        }
                    }
                    std::printf("VX W=%d offset=%d done\n", W2, o);
                    std::fflush(stdout);
                }
            }
            // ---- T7: a pass that dies half way, then the forced reset, then a brand-new request.
            {
                const auto settle = [&](std::vector<RowCap>& out) -> bool {
                    cache.len = depth - kp;
                    for (int j = -kp; j < 0; ++j) { sink.clear(); if (!grab(depth + j, 1, false, sink)) return false; }
                    return grab(depth, 1, false, out);
                };
                std::vector<RowCap> ref;
                if (!settle(ref)) return 2;
                // the failing pass: the hook stops it at block 20, after blocks 0..19 wrote KV and indexer rows
                {
                    ForwardOptions co = fo;
                    co.history = &tokens;
                    co.want_logits = true;
                    co.logits_last_only = false;
                    co.dfly = &cap;
                    co.exact_columns = true;
                    cap.mode = DflyCapture::Mode::verify_window;
                    co.on_block = +[](int b, const float*, void*) -> bool { return b < 20; };
                    cache.len = depth;
                    const std::vector<int32_t> part(tokens.begin() + depth, tokens.begin() + depth + 2);
                    std::vector<float> lg;
                    const bool ran = forward_prefill(path, g, pack, part, lg, err, co);
                    check(!ran && !cap.valid, "fault-injected-pass-fails", 2, 0, -1);
                }
                std::string e5;
                const DflyResetResult rr = dfly_abort_reset(dense, cache, e5);
                check(rr == DflyResetResult::clean && cache.len == 0, "reset-clean", 0, 0, -1);
                std::vector<unsigned char> z;
                if (!snap(z)) return 2;
                bool zero = z.size() == 5 * sizeof(int32_t);
                for (unsigned char c : z) zero = zero && c == 0;
                check(zero, "reset-state-zero", 0, 0, -1);
                // a new request: prefill the same prefix in chunks, then the same decode step
                cache.len = 0;
                std::vector<float> lg0;
                bool ok = true;
                for (int at = 0; ok && at < depth; at += chunk) ok = run(at, std::min(chunk, depth - at), false, lg0);
                std::vector<RowCap> again;
                ok = ok && settle(again);
                check(ok && again.size() == 1 && again[0].logits == ref[0].logits && again[0].hidden == ref[0].hidden,
                      "after-reset-same-as-before", 0, 0, -1);
                std::printf("VX T7 done\n");
            }
            // T8: return to earlier widths and both sides of the engagement boundary. At depth 2048
            // this exercises all eight graph keys in both directions, after warmup and capture.
            if (depth >= 2 * kp) {
                const int sequence[] = {4, 1, 3, 2, 2, 3, 1, 4};
                for (int cycle = 0; cycle < 3; ++cycle) for (int i = 0; i < 8; ++i) {
                    const int w = sequence[i], at = depth - (i % 2 == 0 ? kp : 0);
                    if (at + w > (int)tokens.size() || at + w > reserve) continue;
                    if (indexer_plan(g.idx_top_k, kp, g.idx_select_tail, at, 1).engaged !=
                        indexer_plan(g.idx_top_k, kp, g.idx_select_tail, at, w).engaged) continue;
                    const auto restart = [&]() {
                        cache.len = depth - 2 * kp;
                        for (int j = depth - 2 * kp; j < at; ++j) {
                            sink.clear();
                            if (!grab(j, 1, false, sink)) return false;
                        }
                        return true;
                    };
                    std::vector<RowCap> ref, got;
                    std::vector<unsigned char> ref_idx, got_idx;
                    if (!restart()) return 2;
                    for (int j = 0; j < w; ++j) if (!grab(at + j, 1, false, ref)) return 2;
                    if (!snap(ref_idx)) return 2;
                    const auto ref_kv = kv_raw(at, at + w);
                    if (!restart() || !grab(at, w, true, got) || !snap(got_idx)) return 2;
                    bool same = got.size() == ref.size();
                    for (std::size_t j = 0; same && j < ref.size(); ++j)
                        same = finite(got[j].logits) && finite(got[j].hidden) &&
                               got[j].logits == ref[j].logits && got[j].hidden == ref[j].hidden &&
                               got[j].sel == ref[j].sel;
                    check(same && got_idx == ref_idx && kv_raw(at, at + w) == ref_kv,
                          "graph-key-switch", w, at - depth, cycle);
                }
                std::printf("VX T8 graph-key-switch done\n");
            }
            std::printf("VX_RESULT %s checks=%ld fails=%ld\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
            return fails == 0 ? 0 : 1;
        }

        // Use the same tokens and weights to compare eager and graph execution.
        if (const char* pv = flag_value(argc, argv, "--verify-probe")) {
            const int W = std::atoi(pv);
            // Independent of the `--verify-bench` width list: the probe makes its own reference rows, and
            // coupling the two only means "the tool rejected me for a width it could have handled".
            if (W < 1 || W > kGemmT || depth + W > (int) tokens.size() || depth + W > reserve) {
                std::fprintf(stderr,
                             "hy4_flash: --verify-probe takes 1..%d and needs depth + W ids and cache "
                             "positions (W %d, depth %d, %zu ids, %d reserved)\n",
                             kGemmT, W, depth, tokens.size(), reserve);
                return 2;
            }
            // Read the per-block head count for sliding and sparse attention.
            std::vector<std::size_t> attn_w((std::size_t) g.layers.size(), 0);
            for (std::size_t b = 0; b < g.layers.size(); ++b)
                attn_w[b] = (std::size_t) g.v_head_dim * (std::size_t) g.layers[b].n_heads;
            struct Probe {
                int n_tok = 1, top_k = 0;
                std::size_t width = 0;                              // floats of state per token
                const std::vector<std::size_t>* attn_w = nullptr;   // block -> floats of attention output per token
                std::map<int, std::vector<float>> state;            // block -> [width * n_tok]
                std::map<int, std::vector<float>> attn;             // block -> [attn_width * n_tok]
                std::map<int, std::vector<int32_t>> ids;            // block -> [top_k * n_tok]
                std::string err;
            };
            const auto on_block = +[](int block, const float* state, void* user) -> bool {
                auto* p = static_cast<Probe*>(user);
                std::vector<float>& dst = p->state[block];
                dst.resize(p->width * (std::size_t) p->n_tok);
                if (cudaMemcpy(dst.data(), state, dst.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    p->err = "block " + std::to_string(block) + ": state copy failed";
                    return false;
                }
                return true;
            };
            const auto on_attn = +[](int block, const float* kqv, void* user) -> void {
                auto* p = static_cast<Probe*>(user);
                if (p->attn_w == nullptr || (std::size_t) block >= p->attn_w->size()) return;
                std::vector<float>& dst = p->attn[block];
                dst.resize((*p->attn_w)[(std::size_t) block] * (std::size_t) p->n_tok);
                if (cudaMemcpy(dst.data(), kqv, dst.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    dst.clear();
                }
            };
            const auto on_routing = +[](int block, const int32_t* ids, void* user) -> void {
                auto* p = static_cast<Probe*>(user);
                std::vector<int32_t>& dst = p->ids[block];
                dst.resize((std::size_t) p->top_k * (std::size_t) p->n_tok);
                if (cudaMemcpy(dst.data(), ids, dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    dst.clear();
                }
            };
            const auto probe_run = [&](int at, int n, Probe* pr, std::vector<float>& out) -> bool {
                const std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
                ForwardOptions co = fo;
                co.history = &tokens;
                co.want_logits = true;
                co.logits_last_only = false;
                if (pr != nullptr) {
                    pr->n_tok = n;
                    pr->width = (std::size_t) g.hc_width();
                    pr->attn_w = &attn_w;
                    pr->top_k = g.top_k;
                    pr->state.clear();
                    pr->attn.clear();
                    pr->ids.clear();
                    co.on_block = on_block;
                    co.on_attn = on_attn;
                    co.on_routing = on_routing;
                    co.user = pr;
                }
                if (!forward_prefill(path, g, pack, part, out, err, co)) {
                    std::fprintf(stderr, "\nhy4_flash: --verify-probe at %d (+%d): %s%s\n", at, n, err.c_str(),
                                 pr != nullptr && !pr->err.empty() ? (" / " + pr->err).c_str() : "");
                    return false;
                }
                return true;
            };
            // A row of logits, or a block's state slice for one token, against the same thing from another
            // pass: the largest absolute gap and how many floats are not identical.
            const auto cmp = [](const float* a, const float* b, std::size_t n) {
                struct D { double max_abs; long ndiff; };
                D d{0.0, 0};
                for (std::size_t i = 0; i < n; ++i) {
                    const double g2 = std::fabs((double) a[i] - (double) b[i]);
                    if (g2 > d.max_abs) d.max_abs = g2;
                    if (a[i] != b[i]) ++d.ndiff;
                }
                return d;
            };
            const auto env_on = [](const char* name, bool dflt) {
                const char* v = std::getenv(name);
                return v == nullptr ? dflt : std::atoi(v) != 0;
            };
            std::printf("VP_CONF depth=%d W=%d per_query=%d multi_exact=%d graphs=%d experts_resident=%d "
                        "width=%d top_k=%d\n",
                        depth, W, env_on("STRATA_HY4_FLASH_VERIFY_PER_QUERY", false) ? 1 : 0,
                        own::mmvq_multi_exact() ? 1 : 0, env_on("STRATA_HY4_FLASH_GRAPHS", true) ? 1 : 0,
                        resident ? 1 : 0, g.hc_width(), g.top_k);

            // A: eager single-token reference, every block kept.
            std::vector<Probe> pa((std::size_t) W);
            std::vector<std::vector<float>> la((std::size_t) W);
            for (int j = 0; j < W; ++j)
                if (!probe_run(depth + j, 1, &pa[(std::size_t) j], la[(std::size_t) j])) return 2;
            // B: the same steps with no hooks, so the first captures a graph and the rest replay it.
            cache.len = depth;
            std::vector<std::vector<float>> lb((std::size_t) W);
            for (int j = 0; j < W; ++j)
                if (!probe_run(depth + j, 1, nullptr, lb[(std::size_t) j])) return 2;
            for (int j = 0; j < W; ++j) {
                const auto d = cmp(la[(std::size_t) j].data(), lb[(std::size_t) j].data(), (std::size_t) vocab);
                std::printf("VPGRAPH row=%d eager_vs_graph_max_abs=%.3g ndiff=%ld\n", j, d.max_abs, d.ndiff);
            }
            // The KV rows the pass itself wrote, which split a block in two: `mla_project` (and the FP16
            // append) on one side, the attention and the FFN on the other. The residual state after a
            // block does not say which, and the two want different fixes.
            const auto half_to_float = [](std::uint16_t h) {
                const std::uint32_t sign = (std::uint32_t) (h & 0x8000u) << 16;
                const std::uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
                std::uint32_t bits;
                if (exp == 0) {
                    if (man == 0) bits = sign;                           // +-0
                    else {                                               // subnormal: renormalise
                        std::uint32_t e = 127 - 15 + 1, m = man;
                        while ((m & 0x400u) == 0) { m <<= 1; --e; }
                        bits = sign | (e << 23) | ((m & 0x3ffu) << 13);
                    }
                } else if (exp == 0x1fu) {
                    bits = sign | 0x7f800000u | (man << 13);             // inf / NaN
                } else {
                    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
                }
                float f;
                std::memcpy(&f, &bits, sizeof f);
                return f;
            };
            const auto kv_snapshot = [&](std::vector<std::vector<float>>& out) {
                out.assign(cache.kv_cmpr.size(), {});
                const std::size_t row = (std::size_t) cache.kv_lora + (std::size_t) cache.n_rot;
                std::vector<std::uint16_t> h((std::size_t) cache.kv_lora), hp((std::size_t) cache.n_rot);
                for (std::size_t b = 0; b < cache.kv_cmpr.size(); ++b) {
                    out[b].assign(row * (std::size_t) W, 0.f);
                    for (int j = 0; j < W; ++j) {
                        const std::size_t at = (std::size_t) (depth + j);
                        cudaMemcpy(h.data(),
                                   (const std::uint16_t*) cache.kv_cmpr[b] + at * (std::size_t) cache.kv_lora,
                                   h.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hp.data(),
                                   (const std::uint16_t*) cache.k_pe[b] + at * (std::size_t) cache.n_rot,
                                   hp.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
                        for (std::size_t i = 0; i < h.size(); ++i)
                            out[b][(std::size_t) j * row + i] = half_to_float(h[i]);
                        for (std::size_t i = 0; i < hp.size(); ++i)
                            out[b][(std::size_t) j * row + h.size() + i] = half_to_float(hp[i]);
                    }
                }
            };
            std::vector<std::vector<float>> kv_a, kv_d;
            if (kv_format(cache) == kKvF16) kv_snapshot(kv_a);

            // C: one W-token pass over the same tokens.
            cache.len = depth;
            Probe pc;
            std::vector<float> lc;
            if (!probe_run(depth, W, &pc, lc)) return 2;
            cache.len = depth;

            // Feed reference block states to isolate errors introduced within each block.
            Probe pd;
            std::vector<float> ld;
            std::map<int, float*> teach;                   // block -> device [width, W], A's rows side by side
            {
                std::vector<float> host;
                for (const auto& kv : pa[0].state) {
                    const int b = kv.first;
                    host.assign(pc.width * (std::size_t) W, 0.f);
                    bool have = true;
                    for (int j = 0; j < W && have; ++j) {
                        const auto it = pa[(std::size_t) j].state.find(b);
                        have = it != pa[(std::size_t) j].state.end() && it->second.size() == pc.width;
                        if (have)
                            std::copy(it->second.begin(), it->second.end(),
                                      host.begin() + (std::size_t) j * pc.width);
                    }
                    if (!have) continue;
                    float* dev = nullptr;
                    if (cudaMalloc(&dev, host.size() * sizeof(float)) != cudaSuccess ||
                        cudaMemcpy(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) !=
                            cudaSuccess) {
                        cudaGetLastError();
                        std::fprintf(stderr, "hy4_flash: --verify-probe: no room for the teacher state\n");
                        return 2;
                    }
                    teach[b] = dev;
                }
            }
            {
                static std::map<int, float*>* g_teach = nullptr;
                g_teach = &teach;
                const std::vector<int32_t> part(tokens.begin() + depth, tokens.begin() + depth + W);
                ForwardOptions co = fo;
                co.history = &tokens;
                co.want_logits = true;
                co.logits_last_only = false;
                pd.n_tok = W;
                pd.width = (std::size_t) g.hc_width();
                pd.attn_w = &attn_w;
                pd.top_k = g.top_k;
                co.on_block = on_block;
                co.on_attn = on_attn;
                co.user = &pd;
                co.teacher_state = +[](int block, void*) -> const float* {
                    const auto it = g_teach->find(block);
                    return it == g_teach->end() ? nullptr : it->second;
                };
                if (!forward_prefill(path, g, pack, part, ld, err, co)) {
                    std::fprintf(stderr, "\nhy4_flash: --verify-probe (teacher) at %d (+%d): %s\n", depth, W,
                                 err.c_str());
                    return 2;
                }
                cache.len = depth;
            }
            for (const auto& kv : teach) cudaFree(kv.second);
            if (kv_format(cache) == kKvF16) {
                kv_snapshot(kv_d);
                const std::size_t row = (std::size_t) cache.kv_lora + (std::size_t) cache.n_rot;
                for (int j = 0; j < W; ++j) {
                    int first = -1;
                    double worst = 0.0;
                    long bad = 0;
                    for (std::size_t b = 0; b < kv_a.size() && b < kv_d.size(); ++b) {
                        if (kv_a[b].empty() || kv_d[b].empty()) continue;
                        const auto d = cmp(kv_d[b].data() + (std::size_t) j * row,
                                           kv_a[b].data() + (std::size_t) j * row, row);
                        if (d.ndiff > 0) {
                            if (first < 0) first = (int) b;
                            ++bad;
                            if (d.max_abs > worst) worst = d.max_abs;
                        }
                    }
                    std::printf("VPKV row=%d first_block=%d blocks_with_diff=%ld worst_max_abs=%.3g\n", j,
                                first, bad, worst);
                }
            }

            std::vector<int> blocks;
            for (const auto& kv : pc.state) blocks.push_back(kv.first);
            std::sort(blocks.begin(), blocks.end());
            // Per block, what THIS block generated for each row (phase D), most-guilty first.
            for (int j = 0; j < W; ++j) {
                struct G { int block; double max_abs; long ndiff; };
                std::vector<G> gen;
                for (int b : blocks) {
                    const auto itd = pd.state.find(b);
                    const auto itr = pa[(std::size_t) j].state.find(b);
                    if (itd == pd.state.end() || itr == pa[(std::size_t) j].state.end()) continue;
                    const auto d = cmp(itd->second.data() + (std::size_t) j * pd.width,
                                       itr->second.data(), pd.width);
                    if (d.ndiff > 0) gen.push_back(G{b, d.max_abs, d.ndiff});
                }
                std::sort(gen.begin(), gen.end(), [](const G& x, const G& y) { return x.max_abs > y.max_abs; });
                std::printf("VPGEN row=%d generating_blocks=%zu of %zu", j, gen.size(), blocks.size());
                for (std::size_t i = 0; i < gen.size() && i < 8; ++i)
                    std::printf(" | blk %d %.3g (%ld)", gen[i].block, gen[i].max_abs, gen[i].ndiff);
                std::printf("\n");
                // ...and for each of those blocks, whether the ATTENTION half already differs. The state
                // after the block cannot say; `mla_attention`'s own output can.
                for (std::size_t i = 0; i < gen.size() && i < 8; ++i) {
                    const int b = gen[i].block;
                    const auto ia = pd.attn.find(b);
                    const auto ir = pa[(std::size_t) j].attn.find(b);
                    if (ia == pd.attn.end() || ir == pa[(std::size_t) j].attn.end() || ia->second.empty() ||
                        ir->second.empty())
                        continue;
                    const std::size_t aw = attn_w[(std::size_t) b];
                    if (ia->second.size() < aw * (std::size_t) W || ir->second.size() < aw) continue;
                    const auto d = cmp(ia->second.data() + (std::size_t) j * aw, ir->second.data(), aw);
                    std::printf("VPATTN row=%d block=%d heads=%d attn_max_abs=%.3g attn_ndiff=%ld of %zu "
                                "-> %s half\n",
                                j, b, (int) g.layers[(std::size_t) b].n_heads, d.max_abs, d.ndiff, aw,
                                d.ndiff > 0 ? "ATTENTION" : "FFN");
                }
            }
            for (int j = 0; j < W; ++j) {
                const Probe& ref_p = pa[(std::size_t) j];
                int first = -1, first_ids = -1, ndirty = 0;
                double last_abs = 0.0;
                for (int b : blocks) {
                    const auto itc = pc.state.find(b);
                    const auto itr = ref_p.state.find(b);
                    if (itc == pc.state.end() || itr == ref_p.state.end()) continue;
                    const float* row = itc->second.data() + (std::size_t) j * pc.width;
                    const auto d = cmp(row, itr->second.data(), pc.width);
                    if (d.ndiff > 0) {
                        if (first < 0) first = b;
                        ++ndirty;
                        last_abs = d.max_abs;
                    }
                    // Printed for the first few parting blocks only: enough to see where it starts and how
                    // it grows, without 43 lines a row.
                    if (first >= 0 && b <= first + 2)
                        std::printf("VPBLK row=%d block=%d max_abs=%.3g ndiff=%ld of %zu\n", j, b, d.max_abs,
                                    d.ndiff, pc.width);
                    const auto ic = pc.ids.find(b);
                    const auto ir = ref_p.ids.find(b);
                    if (ic != pc.ids.end() && ir != ref_p.ids.end() && !ic->second.empty() &&
                        !ir->second.empty()) {
                        const std::int32_t* a2 = ic->second.data() + (std::size_t) j * pc.top_k;
                        long bad = 0;
                        for (int t = 0; t < pc.top_k; ++t)
                            if (a2[t] != ir->second[(std::size_t) t]) ++bad;
                        if (bad > 0 && first_ids < 0) {
                            first_ids = b;
                            std::printf("VPIDS row=%d block=%d expert_ids_differ=%ld of %d\n", j, b, bad,
                                        pc.top_k);
                        }
                    }
                }
                const auto dl = cmp(lc.data() + (std::size_t) j * (std::size_t) vocab, la[(std::size_t) j].data(),
                                    (std::size_t) vocab);
                std::printf("VPROW row=%d first_block=%d first_routing_block=%d dirty_blocks=%d of %zu "
                            "last_block_max_abs=%.3g logits_max_abs=%.3g logits_ndiff=%ld\n",
                            j, first, first_ids, ndirty, blocks.size(), last_abs, dl.max_abs, dl.ndiff);
            }
            std::fflush(stdout);
            return 0;
        }

        // the reference rows: plain decode, one token a call
        std::vector<std::vector<float>> ref((std::size_t) max_w);
        for (int j = 0; j < max_w; ++j)
            if (!run(depth + j, 1, true, ref[(std::size_t) j])) return 2;
        cache.len = depth;
        std::vector<double> ar;
        for (int j = 0; j < ar_warm + ar_steps; ++j) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!run(depth + j, 1, true, lg)) return 2;
            if (j >= ar_warm) ar.push_back(ms_since(t0));
        }
        cache.len = depth;
        std::size_t vfree = 0, vtotal = 0;
        own::mem_info(&vfree, &vtotal);
        const auto a = summary(ar);
        std::printf("VB_CONF depth=%d reps=%d ar_steps=%d multi_exact=%d experts_resident=%d free_mib=%zu "
                    "total_mib=%zu\n",
                    depth, reps, ar_steps, own::mmvq_multi_exact() ? 1 : 0, resident ? 1 : 0,
                    vfree >> 20, vtotal >> 20);
        std::printf("VB,W,mode,depth,median_ms,p10_ms,p90_ms,n,ratio_to_ar\n");
        std::printf("VB,1,ar,%d,%.3f,%.3f,%.3f,%zu,1.000\n", depth, a.med, a.p10, a.p90, ar.size());
        std::vector<std::vector<double>> times(widths.size());
        // Only this loop, for `nsys profile --capture-range=cudaProfilerApi`; a no-op without a profiler.
        cudaProfilerStart();
        for (int rep = 0; rep < reps; ++rep) {
            for (std::size_t k = 0; k < widths.size(); ++k) {
                const std::size_t wi = (k + (std::size_t) rep) % widths.size();
                const int W = widths[wi];
                const auto t0 = std::chrono::steady_clock::now();
                if (!run(depth, W, true, lg)) return 2;
                times[wi].push_back(ms_since(t0));
                cache.len = depth;
                if (rep != 0) continue;
                // Compare the entire vocabulary row against the corresponding decode step.
                for (int j = 0; j < W; ++j) {
                    const float* row = lg.data() + (std::size_t) j * (std::size_t) vocab;
                    const float* rr = ref[(std::size_t) j].data();
                    double max_abs = 0.0;
                    long ndiff = 0;
                    int64_t am = 0, ar0 = 0, ar1 = -1;
                    for (int64_t v = 0; v < vocab; ++v) {
                        const double d = std::fabs((double) row[v] - (double) rr[v]);
                        if (d > max_abs) max_abs = d;
                        if (row[v] != rr[v]) ++ndiff;
                        if (row[v] > row[am]) am = v;
                        if (rr[v] > rr[ar0]) { ar1 = ar0; ar0 = v; }
                        else if (v != ar0 && (ar1 < 0 || rr[v] > rr[ar1])) ar1 = v;
                    }
                    std::printf("VBPAR W=%d row=%d max_abs=%.3g ndiff=%ld argmax_eq=%d ref_top1_top2=%.4f\n", W, j,
                                max_abs, ndiff, am == ar0 ? 1 : 0,
                                ar1 >= 0 ? (double) (rr[ar0] - rr[ar1]) : 0.0);
                }
            }
        }
        cudaProfilerStop();
        for (std::size_t wi = 0; wi < widths.size(); ++wi) {
            const auto s = summary(times[wi]);
            std::printf("VB,%d,verify,%d,%.3f,%.3f,%.3f,%zu,%.3f\n", widths[wi], depth, s.med, s.p10, s.p90,
                        times[wi].size(), a.med > 0.0 ? s.med / a.med : 0.0);
        }
        std::fflush(stdout);
        return 0;
    }

    // The CLI and server use the same DFly / Zero-VRAM Suffix generation loop (Plan 2 E2-E4).
    const char* draft_kind = flag_value(argc, argv, "--draft");
    std::string draft_model;
    int draft_max = 3;
    bool draft_max_explicit = false;
    bool draft_has_dfly = false;
    bool draft_enable_suffix = false;
    DflyWindow draft_window = DflyWindow::confidence;
    if (draft_kind != nullptr) {
        const std::string dk(draft_kind);
        if (dk == "off" || dk == "none") {
            draft_kind = nullptr;
            draft_max = 0;
        } else if (dk == "dfly" || dk == "dfly2" || dk == "dfly21" || dk == "dfly2.1") {
            draft_has_dfly = true;
            const char* sfx_env = std::getenv("STRATA_HY4_FLASH_SUFFIX_DRAFT");
            draft_enable_suffix = (sfx_env == nullptr || std::atoi(sfx_env) != 0);
        } else if (dk == "suffix") {
            draft_has_dfly = false;
            draft_enable_suffix = true;
            draft_max = 16; // Plan 2 E3: up to 16-32 copy verify tokens
        } else if (dk == "dfly+suffix") {
            draft_has_dfly = true;
            draft_enable_suffix = true;
        } else {
            std::fprintf(stderr, "\nhy4_flash: --draft %s: supported values are dfly, dfly2, dfly21, dfly2.1, suffix, dfly+suffix, off, or none\n", draft_kind);
            return 2;
        }
        if (draft_kind != nullptr) {
            if (has_flag(argc, argv, "--mtp")) {
                std::fprintf(stderr, "\nhy4_flash: --draft %s and --mtp are two drafters; choose one\n", draft_kind);
                return 2;
            }
            if (draft_has_dfly) {
                const char* dm = flag_value(argc, argv, "--draft-model");
                if (dm == nullptr) {
                    std::fprintf(stderr, "\nhy4_flash: --draft %s needs --draft-model PATH (the Q8_0 drafter)\n", draft_kind);
                    return 2;
                }
                if (kv_format(cache) == kKvF32) {
                    std::fprintf(stderr, "hy4_flash: --draft %s requires F16 or Q8_0 KV\n", draft_kind);
                    return 2;
                }
                draft_model = dm;
            }
            const char* dm_val = flag_value(argc, argv, "--draft-max");
            if (!dm_val) dm_val = flag_value(argc, argv, "--draft-tokens");
            if (const char* v = dm_val) {
                char* end = nullptr;
                const long k = std::strtol(v, &end, 10);
                const int lim = draft_has_dfly ? DflyDrafter::kMaxK : 32;
                if (end == v || *end != '\0' || k < 0 || k > lim) {
                    std::fprintf(stderr, "\nhy4_flash: --draft-max %s: must be an integer in 0..%d\n", v, lim);
                    return 2;
                }
                draft_max = (int) k;
                draft_max_explicit = true;
            }
            if (const char* v = flag_value(argc, argv, "--draft-window")) {
                if (!dfly_window_parse(v, draft_window)) {
                    std::fprintf(stderr, "\nhy4_flash: --draft-window %s: fixed or confidence\n", v);
                    return 2;
                }
            } else if (has_flag(argc, argv, "--draft-window")) {
                std::fprintf(stderr, "\nhy4_flash: --draft-window needs fixed or confidence\n");
                return 2;
            }
        }
    // C10: Do not exit with rc=2 when --draft-window is passed without --draft; log warning and continue!
    } else if (flag_value(argc, argv, "--draft-model") != nullptr || flag_value(argc, argv, "--draft-max") != nullptr) {
        std::fprintf(stderr, "\nhy4_flash: --draft-model / --draft-max need --draft dfly|dfly2.1|suffix|dfly+suffix\n");
        return 2;
    } else if (has_flag(argc, argv, "--draft-window")) {
        std::fprintf(stderr, "hy4_flash: WARNING: --draft-window ignored because drafting is off\n");
    }
    // Plan 2 E4: optional OpenAI `prediction` token sequence for suffix seeding.
    std::vector<int32_t> prediction_tokens;
    if (const char* pred_arg = flag_value(argc, argv, "--prediction")) {
        for (const char* p = pred_arg; *p != '\0';) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            prediction_tokens.push_back((int32_t) v);
            p = *end == ',' ? end + 1 : end;
        }
    } else if (const char* pf = flag_value(argc, argv, "--prediction-file")) {
        std::ifstream ifs(pf);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        for (const char* p = txt.c_str(); *p != '\0';) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            prediction_tokens.push_back((int32_t) v);
            p = (*end == ',' || *end == ' ' || *end == '\n' || *end == '\r') ? end + 1 : end;
        }
    }
    VisionMode vision_mode = VisionMode::Auto;
    if (const char* vm = flag_value(argc, argv, "--vision-mode")) {
        if (!parse_vision_mode(vm, vision_mode)) {
            std::fprintf(stderr, "hy4_flash: --vision-mode expects auto, cpu, or gpu (got '%s')\n", vm);
            return 2;
        }
    }
    if (serving) {
        // Keep the loaded weights and cache alive across requests.
        std::printf("  serve          %d context positions, chunks of %d; the protocol is the engine's own\n"
                    "                 (GEN / T / DONE on stdin and stdout)\n", reserve,
                    prefill_chunk_max());
        std::fflush(stdout);
        const std::string gguf_path = path, pack_path = pack;
        ServeState ss{};
        auto cache_option = [&](const char* key, int& out) {
            if (!has_flag(argc, argv, key)) return true;
            const char* value = flag_value(argc, argv, key);
            if (!value) return false;
            const char* end = value + std::strlen(value);
            auto result = std::from_chars(value, end, out);
            return result.ec == std::errc{} && result.ptr == end && out >= 0;
        };
        if (!cache_option("--conversation-cache-mib", ss.conversation_cache_mib) ||
            !cache_option("--conversation-cache-slots", ss.conversation_cache_slots)) {
            std::fprintf(stderr, "hy4-flash conversation cache budgets require nonnegative integers\n");
            return 2;
        }
        if (!has_flag(argc, argv, "--conversation-cache-mib")) {
            ss.conversation_cache_mib = static_cast<int>(
                strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(), 2560));
        }
        if (const char* shard = flag_value(argc, argv, "--vision-shard")) {
#ifdef STRATA_HY4_FLASH_VISION
            ss.vision_shard = shard;
            ss.vision_mode = vision_mode;
            if (!probe_vision(shard, err)) {
                std::fprintf(stderr, "hy4-flash vision: %s\n", err.c_str());
                return 2;
            }
            const VisionMode resolved_vm = resolve_vision_mode(vision_mode);
            std::printf("  vision         %s (mode=%s -> backend=%s)\n", shard,
                        vision_mode_name(vision_mode), vision_mode_name(resolved_vm));
#else
            std::fprintf(stderr, "This build has no hy4-flash vision encoder\n");
            return 2;
#endif
        }
        ss.gguf = &gguf_path;
        ss.pack = &pack_path;
        ss.g = &g;
        ss.cache = &cache;
        ss.fo = &fo;
        ss.max_context = reserve;
        ss.vocab = vocab;
        ss.sampler = sc;
        ss.stop_tokens = stop_ids;
        std::unique_ptr<Mtp> mtp;
        if (has_flag(argc, argv, "--mtp")) {
            int draft = 3;
            if (const char* value = flag_value(argc, argv, "--draft-tokens")) draft = std::atoi(value);
            if (draft < 1 || draft > 7) {
                std::fprintf(stderr, "hy4-flash --draft-tokens must be 1..7\n"); return 2;
            }
            try { mtp = std::make_unique<Mtp>(gguf_path, g, reserve); }
            catch (const std::exception& e) { std::fprintf(stderr,"hy4-flash MTP: %s\n",e.what()); return 2; }
            ss.mtp = mtp.get(); ss.draft_tokens = draft;
        }
        if (const char* sdir = flag_value(argc, argv, "--session-cache-dir")) {
            ss.session_cache_dir = sdir;
        } else if (const char* sdir_env = std::getenv("STRATA_HY4_FLASH_SESSION_DIR")) {
            ss.session_cache_dir = sdir_env;
        } else {
            ss.session_cache_dir = default_session_cache_dir();
        }
        if (has_flag(argc, argv, "--session-cache-max-gib")) {
            const char* v = flag_value(argc, argv, "--session-cache-max-gib");
            char* end = nullptr;
            const double gval = v ? std::strtod(v, &end) : -1.0;
            if (!v || end == v || *end != '\0' || !std::isfinite(gval) || gval < 0.0) {
                std::fprintf(stderr, "hy4-flash --session-cache-max-gib requires a nonnegative finite number\n");
                return 2;
            }
            ss.session_cache_max_gib = gval;
        }
        if (!cache_option("--session-cache-slots", ss.session_cache_slots)) {
            std::fprintf(stderr, "hy4-flash --session-cache-slots requires a nonnegative integer\n");
            return 2;
        }
        // Remember the explicit selection before load and warmup can drop a drafter.
        if (strict_serve) {
            if (ss.mtp) {
                requested.drafter = execution::DrafterKind::mtp;
                requested.draft_tokens = ss.draft_tokens;
            } else if (draft_kind && draft_max > 0) {
                requested.drafter = draft_has_dfly ? execution::DrafterKind::dfly2 : execution::DrafterKind::suffix;
                requested.draft_tokens = draft_max_explicit ? draft_max : 1;
            }
        }
        ss.enable_suffix = draft_enable_suffix;
        // The drafter is read and checked here, before READY.
        // C8: If drafter init/load fails, log a clear warning and fall back to plain decode instead
        // of aborting server startup or failing every request!
        DflyRuntime dfly_rt;
        if (draft_kind != nullptr && draft_max > 0) {
            if (draft_has_dfly) {
                std::string derr;
                if (!dfly_runtime_init(dfly_rt, g, derr) || !dfly_rt.drafter.load(draft_model, g, derr)) {
                    std::fprintf(stderr,
                                 "hy4_flash: WARNING: --draft %s unavailable (%s); continuing in plain decode\n",
                                 draft_kind, derr.c_str());
                    draft_has_dfly = false;
                    fo.draft_vram_reserve = 0;
                    ss.dfly = nullptr;
                    ss.dfly_model = nullptr;
                } else {
                    // Drafter weights are loaded, but dfly_rt.bind() still allocates capture/draft KV scratch.
                    fo.draft_vram_reserve = 256ull << 20;
                    if (!draft_max_explicit && dfly_rt.drafter.schema_version() >= 2) {
                        draft_max = DflyDrafter::kMaxK;
                    }
                    std::printf("  draft          dfly v2.%d%s, k <= %d, window %s, %s; every request, sample-and-match\n",
                                dfly_rt.drafter.schema_version() >= 2 ? 1 : 0,
                                draft_enable_suffix ? "+suffix" : "",
                                draft_max, dfly_window_name(draft_window), draft_model.c_str());
                    std::fflush(stdout);
                    ss.dfly = &dfly_rt;
                    ss.dfly_model = &draft_model;
                    ss.dfly_k_max = draft_max;
                    ss.dfly_window = draft_window;
                }
            } else {
                std::printf("  draft          suffix (zero-VRAM copy drafter, k <= %d); every request, sample-and-match\n",
                            draft_max);
                std::fflush(stdout);
                ss.dfly = &dfly_rt;
                ss.dfly_model = nullptr;
                ss.dfly_k_max = draft_max;
                ss.dfly_window = draft_window;
            }
        } else if (draft_kind != nullptr) {
            std::printf("  draft          %s OFF: --draft-max 0; plain decoding\n", draft_kind);
        }
        // M1: Allocate dense/pool/indexer/scratch + bind drafter via a 1-token warmup BEFORE READY,
        // with graceful OOM retry ladder (chunk/2 -> free scratch -> drop drafter) so Turn 1 never OOMs!
        const bool skip_pre_ready_warmup = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_SKIP_WARMUP");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (!skip_pre_ready_warmup) {
            const auto t_wu0 = std::chrono::steady_clock::now();
            const std::vector<int32_t> wu_tok = {1};
            std::vector<float> wu_logits;
            bool wu_ok = false;
            std::string werr;
            const int orig_chunk = prefill_compute_chunk();
            for (int attempt = 0; attempt < 3 && !wu_ok; ++attempt) {
                if (attempt == 1) {
                    forward_release_temp_scratch(dense);
                    const int smaller = std::max(128, orig_chunk / 2);
                    forward_set_prefill_chunk_cap(smaller);
                    std::fprintf(stderr, "hy4_flash: pre-READY warmup OOM retry 1: stepping chunk %d -> %d\n",
                                 orig_chunk, smaller);
                } else if (attempt == 2) {
                    forward_release_temp_scratch(dense);
                    if (ss.dfly != nullptr && draft_has_dfly) {
                        dfly_rt.drafter.unbind();
                        dfly_rt.tail.release();
                        dfly_rt.win.release();
                        ss.dfly = nullptr;
                        ss.dfly_model = nullptr;
                        draft_has_dfly = false;
                        fo.draft_vram_reserve = 0;
                        std::fprintf(stderr, "hy4_flash: pre-READY warmup OOM retry 2: dropping drafter to fit target\n");
                    } else {
                        break;
                    }
                }
                cache.len = 0;
                ForwardOptions wu_opt = fo;
                wu_opt.history = &wu_tok;
                wu_opt.want_logits = true;
                wu_opt.logits_last_only = true;
                wu_opt.no_engram = true; // Warmup tests GPU dense/pool/indexer/scratch without blocking on cold Engram I/O!
                werr.clear();
                wu_ok = forward_prefill(gguf_path, g, pack_path, wu_tok, wu_logits, werr, wu_opt);
                if (!wu_ok) {
                    std::fprintf(stderr, "hy4_flash: pre-READY warmup attempt %d failed: %s\n", attempt + 1, werr.c_str());
                    std::string rerr;
                    (void) dfly_abort_reset(dense, cache, rerr);
                }
            }
            if (wu_ok) {
                if (ss.dfly != nullptr && draft_has_dfly && dfly_rt.drafter.loaded() && !dfly_rt.drafter.bound()) {
                    std::string berr;
                    if (!dfly_rt.drafter.bind(dense, cache, berr)) {
                        std::fprintf(stderr,
                                     "hy4_flash: WARNING: pre-READY drafter bind failed (%s); continuing in plain decode\n",
                                     berr.c_str());
                        ss.dfly = nullptr;
                        ss.dfly_model = nullptr;
                        draft_has_dfly = false;
                    }
                }
                std::string rerr;
                (void) dfly_abort_reset(dense, cache, rerr);
                // D4: Pre-warm hot/initial expert pool slots before READY (0% -> seeded cache, bounded <=250 ms).
                forward_prewarm_expert_pool(dense, g, fo);
                const double wu_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_wu0).count();
                std::fprintf(stderr, "HY4_FLASH_PRE_READY_WARMUP ok=1 ms=%.1f chunk=%d drafter=%d\n",
                             wu_ms, prefill_compute_chunk(), (ss.dfly != nullptr && draft_has_dfly) ? 1 : 0);
            } else {
                std::fprintf(stderr, "hy4_flash: pre-READY warmup exhausted retries: %s\n", werr.c_str());
                return 2;
            }
        }
        {
            const auto at_feat = detect_arch_tuning(own::engine_device());
            auto ef_on = [](const char* n, bool def) {
                const char* v = std::getenv(n);
                return v ? (std::atoi(v) != 0) : def;
            };
            const std::string rp_feat = fo.route_prior_lambda > 0.0f
                ? (" route_prior=" + std::to_string(fo.route_prior_lambda)) : std::string();
            std::fprintf(stderr,
                "HY4_FLASH_ACTIVE_FEATURES arch=%s cc=%d sms=%d uma=%d chunk=%d dense_arena=%d pair_gu=%d "
                "pin_mmap=%d prefill_pipe=%d row_plan=%d quant_reuse=%d gpu_sample=%d shared_stream=%d "
                "super_moe=%d lm_prefetch=%d pgemm_bucket=%d idx_fast=%d idx_tc=%d "
                "fused_moe_v2=%d moe_backend=%s dense_bf16=%d dense_w8a8=%d legacy_tc=%d "
                "verify_dedup_v2=%d smem_iq=%d bf16_r4=%d fused_cpu_gu=%d cache_complement=1 sam128k=1 cost_learner=1 "
                "t1_planner=%d dev_hits_plan=%d win_wave_pipe=%d engram_inplace=1 "
                "q8_i8tc=%d bf16_f16=%d bf16_sg=%d q8_pack=%d pin_embd=%d out_q8=%d bf16_lm=%d "
                "res_pdl=%d l2_mib=%d smoe_max=%d c4_pf=%d async_rw=1 mla_wr=%d idx_tc2=%d hc_v2=1 eng_c2=1 "
                "session_3tier_spill=%d "
                "c7_vmm=%d c8_c13=%d c8_gpu_ver=%d c9_l2_win=%d c9_fp4_tc=%d c10_zd_t0=%d c11_w32=%d "
                "pb_q8tc=%d pb_sm86_moe=%d pb_ada_fp8=%d pb_vhead=%d pb_slab=%d pb_leg_moe=%d pb_leg_idx=%d pb_p61=%d pb_p60=%d "
                "suffix_default=%d win_graph_flat=1 dfly_cold_guard=1 draft_window=%s%s\n",
                at_feat.name, at_feat.cc, at_feat.sm_count, at_feat.unified_memory ? 1 : 0, prefill_compute_chunk(),
                ef_on("STRATA_HY4_FLASH_DENSE_ARENA", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_RESIDENT_PAIR_GU", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PIN_EXPERT_MMAP", !at_feat.unified_memory) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PREFILL_PIPELINE", !at_feat.unified_memory) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PREFILL_ROW_PLAN", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PREFILL_QUANT_REUSE", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_GPU_SAMPLE", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_ASYNC_SHARED_STREAM", at_feat.allow_async_shared_stream) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PREFILL_SUPER_MOE", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PREFILL_LM_ASYNC", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_PGEMM_BUCKET", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_IDX_FAST", true) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_IDX_TC", false) && at_feat.cc >= 80) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_FUSED_MOE_V2", true) ? 1 : 0,
                prefill_moe_v2_backend_name(),
                (ef_on("STRATA_HY4_FLASH_DENSE_BF16", true) && at_feat.allow_dense_bf16_tc) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_DENSE_W8A8", false) && at_feat.allow_dense_w8a8) ? 1 : 0,
                at_feat.allow_legacy_tc ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_VERIFY_DEDUP_V2", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_SMEM_IQ", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_BF16_R4", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_FUSED_CPU_GU", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_T1_PLANNER", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_WINDOW_DEVICE_PLAN", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_WINDOW_PARALLEL_PIPELINE", true) ? 1 : 0,
                (ef_on("STRATA_PGEMM_DENSE_INT8", at_feat.allow_dense_q8_int8_tc)) ? 1 : 0,
                at_feat.allow_bf16_batched_f16 ? 1 : 0,
                at_feat.allow_bf16_f32_sgemm ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_DENSE_Q8_PACKED", !at_feat.allow_dense_q8_int8_tc && at_feat.cc >= 80)) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_HOST_PIN_EMBD", at_feat.host_pin_token_embd)) ? 1 : 0,
                (!fo.lm_head_bf16 && ef_on("STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT", at_feat.quantize_output_q8_tight)) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_BF16_LM_STATE", at_feat.bf16_layer_major_state)) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_PDL", at_feat.resident_pdl_default)) ? 1 : 0,
                at_feat.l2_persist_mib,
                at_feat.super_moe_max_tok,
                at_feat.c4_prefetch_experts,
                (ef_on("STRATA_HY4_FLASH_WHOLE_ROW_MLA", false) && at_feat.cc >= 80) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_IDX_BF16_TC", at_feat.cc >= 80)) ? 1 : 0,
                (!ss.session_cache_dir.empty() && !is_session_dir_disabled(ss.session_cache_dir) &&
                 ss.session_cache_max_gib > 0.0 && ss.session_cache_slots > 0) ? 1 : 0,
                cache.elastic ? 1 : 0,
                dfly_cond::compiled_with_cuda13_cond_graphs() ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_GPU_GREEDY_VERIFY", true) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_L2_PERSIST_WINDOW", false) && at_feat.l2_persist_mib > 0 && at_feat.cc >= 80) ? 1 : 0,
                sm120_moe::sm120_available() ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_C10_TIER0_ZD", true) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_WIDE_VERIFY_W32", true) ? 1 : 0,
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                (ef_on("STRATA_HY4_FLASH_PB_Q8_TC", false) && (at_feat.cc == 80 || at_feat.cc == 86 || at_feat.cc == 89)) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_SM86_MOE_V2", true) && at_feat.cc == 86) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_ADA_FP8_DENSE", false) && at_feat.cc == 89) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_VHEAD_BITPLANE", own::vhead_bitplane_auto_eligible()) && own::vhead_bitplane_hw_supported()) ? 1 : 0,
                ef_on("STRATA_HY4_FLASH_SLAB_TIERPOOL_V2", true) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_FUSED_MOE_LEGACY_V2", true) && fused_moe_legacy_v2::available()) ? 1 : 0,
                (ef_on("STRATA_HY4_FLASH_IDX_HMMA_LEGACY", true) && own::indexer_hmma_legacy_supported()) ? 1 : 0,
                pgemm::pascal_dp4a_device_supported() ? 1 : 0,
                sm60::sm60_device_is_gp100() ? 1 : 0,
#else
                0, 0, 0, 0, 0, 0, 0, 0, 0,
#endif
                ef_on("STRATA_HY4_FLASH_SUFFIX_DRAFT", true) ? 1 : 0,
                dfly_window_name(draft_window), rp_feat.c_str());
        }
        if (strict_serve) {
            const auto plan = serve_execution(ss, requested);
            if (!plan) {
                std::fprintf(stderr, "hy4_flash: EngineBuilder: %s\n", plan.error);
                return 2;
            }
            std::fprintf(stderr, "hy4_flash: EngineBuilder: %d session, %d decode row, %d verify rows\n",
                         plan.sequences, plan.decode_rows, plan.verify_rows);
        }
        return serve_loop(ss);
    }
    {
        const auto at_feat = detect_arch_tuning(own::engine_device());
        auto ef_on = [](const char* n, bool def) {
            const char* v = std::getenv(n);
            return v ? (std::atoi(v) != 0) : def;
        };
        const std::string rp_feat = fo.route_prior_lambda > 0.0f
            ? (" route_prior=" + std::to_string(fo.route_prior_lambda)) : std::string();
        std::fprintf(stderr,
            "HY4_FLASH_ACTIVE_FEATURES arch=%s cc=%d sms=%d uma=%d chunk=%d dense_arena=%d pair_gu=%d "
            "pin_mmap=%d prefill_pipe=%d row_plan=%d quant_reuse=%d gpu_sample=%d shared_stream=%d "
            "super_moe=%d lm_prefetch=%d pgemm_bucket=%d idx_fast=%d idx_tc=%d "
            "fused_moe_v2=%d moe_backend=%s dense_bf16=%d dense_w8a8=%d legacy_tc=%d "
            "verify_dedup_v2=%d smem_iq=%d bf16_r4=%d fused_cpu_gu=%d cache_complement=1 sam128k=1 cost_learner=1 "
            "t1_planner=%d dev_hits_plan=%d win_wave_pipe=%d engram_inplace=1 "
            "q8_i8tc=%d bf16_f16=%d bf16_sg=%d q8_pack=%d pin_embd=%d out_q8=%d bf16_lm=%d "
            "res_pdl=%d l2_mib=%d smoe_max=%d c4_pf=%d async_rw=1 mla_wr=%d idx_tc2=%d hc_v2=1 eng_c2=1 "
            "c7_vmm=%d c8_c13=%d c8_gpu_ver=%d c9_l2_win=%d c9_fp4_tc=%d c10_zd_t0=%d c11_w32=%d "
            "pb_q8tc=%d pb_sm86_moe=%d pb_ada_fp8=%d pb_vhead=%d pb_slab=%d pb_leg_moe=%d pb_leg_idx=%d pb_p61=%d pb_p60=%d "
            "suffix_default=%d win_graph_flat=1 dfly_cold_guard=1 draft_window=%s%s\n",
            at_feat.name, at_feat.cc, at_feat.sm_count, at_feat.unified_memory ? 1 : 0, prefill_compute_chunk(),
            ef_on("STRATA_HY4_FLASH_DENSE_ARENA", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_RESIDENT_PAIR_GU", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PIN_EXPERT_MMAP", !at_feat.unified_memory) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PREFILL_PIPELINE", !at_feat.unified_memory) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PREFILL_ROW_PLAN", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PREFILL_QUANT_REUSE", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_GPU_SAMPLE", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_ASYNC_SHARED_STREAM", at_feat.allow_async_shared_stream) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PREFILL_SUPER_MOE", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PREFILL_LM_ASYNC", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_PGEMM_BUCKET", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_IDX_FAST", true) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_IDX_TC", false) && at_feat.cc >= 80) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_FUSED_MOE_V2", true) ? 1 : 0,
            prefill_moe_v2_backend_name(),
            (ef_on("STRATA_HY4_FLASH_DENSE_BF16", true) && at_feat.allow_dense_bf16_tc) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_DENSE_W8A8", false) && at_feat.allow_dense_w8a8) ? 1 : 0,
            at_feat.allow_legacy_tc ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_VERIFY_DEDUP_V2", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_SMEM_IQ", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_BF16_R4", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_FUSED_CPU_GU", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_T1_PLANNER", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_WINDOW_DEVICE_PLAN", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_WINDOW_PARALLEL_PIPELINE", true) ? 1 : 0,
            (ef_on("STRATA_PGEMM_DENSE_INT8", at_feat.allow_dense_q8_int8_tc)) ? 1 : 0,
            at_feat.allow_bf16_batched_f16 ? 1 : 0,
            at_feat.allow_bf16_f32_sgemm ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_DENSE_Q8_PACKED", !at_feat.allow_dense_q8_int8_tc && at_feat.cc >= 80)) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_HOST_PIN_EMBD", at_feat.host_pin_token_embd)) ? 1 : 0,
            (!fo.lm_head_bf16 && ef_on("STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT", at_feat.quantize_output_q8_tight)) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_BF16_LM_STATE", at_feat.bf16_layer_major_state)) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_PDL", at_feat.resident_pdl_default)) ? 1 : 0,
            at_feat.l2_persist_mib,
            at_feat.super_moe_max_tok,
            at_feat.c4_prefetch_experts,
            (ef_on("STRATA_HY4_FLASH_WHOLE_ROW_MLA", false) && at_feat.cc >= 80) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_IDX_BF16_TC", at_feat.cc >= 80)) ? 1 : 0,
            cache.elastic ? 1 : 0,
            dfly_cond::compiled_with_cuda13_cond_graphs() ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_GPU_GREEDY_VERIFY", true) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_L2_PERSIST_WINDOW", false) && at_feat.l2_persist_mib > 0 && at_feat.cc >= 80) ? 1 : 0,
            sm120_moe::sm120_available() ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_C10_TIER0_ZD", true) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_WIDE_VERIFY_W32", true) ? 1 : 0,
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            (ef_on("STRATA_HY4_FLASH_PB_Q8_TC", false) && (at_feat.cc == 80 || at_feat.cc == 86 || at_feat.cc == 89)) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_SM86_MOE_V2", true) && at_feat.cc == 86) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_ADA_FP8_DENSE", false) && at_feat.cc == 89) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_VHEAD_BITPLANE", own::vhead_bitplane_auto_eligible()) && own::vhead_bitplane_hw_supported()) ? 1 : 0,
            ef_on("STRATA_HY4_FLASH_SLAB_TIERPOOL_V2", true) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_FUSED_MOE_LEGACY_V2", true) && fused_moe_legacy_v2::available()) ? 1 : 0,
            (ef_on("STRATA_HY4_FLASH_IDX_HMMA_LEGACY", true) && own::indexer_hmma_legacy_supported()) ? 1 : 0,
            pgemm::pascal_dp4a_device_supported() ? 1 : 0,
            sm60::sm60_device_is_gp100() ? 1 : 0,
#else
            0, 0, 0, 0, 0, 0, 0, 0, 0,
#endif
            ef_on("STRATA_HY4_FLASH_SUFFIX_DRAFT", true) ? 1 : 0,
            dfly_window_name(draft_window), rp_feat.c_str());
    }
    if (!sc.greedy())
        std::printf("                 seed %llu - the same seed, prompt and parameters repeat this run\n",
                    (unsigned long long) sampler.seed());
    if (draft_kind != nullptr) {
        if (draft_max > 0) {
            if (draft_has_dfly && !draft_max_explicit) {
                try {
                    const GgufFile df(draft_model);
                    if (const MetaValue* sv = df.get("hy_v4_next_dfly.schema_version"); sv && sv->u >= 2) {
                        draft_max = DflyDrafter::kMaxK;
                    }
                } catch (...) {}
            }
            SamplerConfig dsc = sc;
            dsc.seed = sampler.seed();
            return run_dfly_cli(path, g, pack, tokens, fo, dense, cache, dsc, stop_ids, max_new, draft_model,
                                draft_max, draft_window, draft_enable_suffix,
                                prediction_tokens.empty() ? nullptr : &prediction_tokens);
        }
        std::printf("  draft          %s OFF for this run: --draft-max 0; plain decoding\n", draft_kind);
    }

    std::vector<int32_t> history = tokens;   // the Engram hash needs the whole sequence, not one step of it
    std::vector<int32_t> step = tokens;
    std::vector<int32_t> produced;
    std::vector<double> step_ms;
    PhaseTime pt{};
    const bool want_phases = std::getenv("STRATA_HY4_FLASH_PHASES") != nullptr;
    PhaseTime warm{};   ///< the same, reset after the first step: step 0 fills the residency and is not typical
    int reported = -1;   ///< the residency size last printed, so growth is reported and nothing else is
    // Split the prompt at the maximum supported forward width.
    const int chunk = prefill_chunk_max();
    // Accumulate prompt phase timings separately from decode.
    PhaseTime pf{};
    long pf_tokens = 0;
    // Time the first chunk separately because it also uploads persistent dense weights.
    PhaseTime pf0{};
    long pf0_tokens = 0;
    std::printf("  prefill        %zu tokens through %d trunk blocks in chunks of %d; the first chunk also\n"
                "                 fills the dense residency, so it is the slow one\n", tokens.size(),
                n_blocks, chunk);
    std::fflush(stdout);
    // Reset the cache between prefill timing repetitions.
    int pf_repeat = 1;
    if (const char* v = flag_value(argc, argv, "--prefill-repeat")) pf_repeat = std::max(1, std::atoi(v));
    for (int pass = 0; pass < pf_repeat; ++pass) {
    if (pass > 0) {
        cache.len = 0;
        pf = PhaseTime{};
        pf_tokens = 0;
    }
    if ((int) tokens.size() > chunk) {
        const auto t_pf = std::chrono::steady_clock::now();
        std::size_t done = 0;
        while (tokens.size() - done > (std::size_t) chunk) {
            const std::vector<int32_t> part(tokens.begin() + (long) done,
                                            tokens.begin() + (long) done + chunk);
            std::vector<float> ignored;
            ForwardOptions co = fo;
            co.history = &history;
            co.want_logits = false;
            if (want_phases) co.timing = done == 0 ? &pf0 : &pf;
            if (!forward_prefill(path, g, pack, part, ignored, err, co)) {
                std::fprintf(stderr, "\nhy4_flash: prompt chunk at %zu: %s\n", done, err.c_str());
                return 2;
            }
            done += (std::size_t) chunk;
            if (done == (std::size_t) chunk) pf0_tokens += chunk;
            else pf_tokens += chunk;
        }
        // The tail goes through the loop below, which wants the logits of its last row.
        step.assign(tokens.begin() + (long) done, tokens.end());
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf).count();
        std::printf("  prompt    %s %zu of %zu tokens cached in %.2f s (%.1f token/s); %zu left for the\n"
                    "                 first generating call\n",
                    pf_repeat > 1 ? (pass == 0 ? "COLD" : "warm") : "    ", done, tokens.size(), secs,
                    secs > 0.0 ? (double) done / secs : 0.0, step.size());
        std::fflush(stdout);
    }
    }   // --prefill-repeat

    for (int n = 0; n < max_new; ++n) {
        std::vector<float> logits;
        std::vector<int32_t> vhead_toks;
        std::vector<float> vhead_scores;
        rd.step = n;
        fo.history = &history;
        // Only use the multi-row head above the GEMM threshold.
        fo.logits_last_only = (int) step.size() > kGemmT;
        const bool want_logits_dump = (std::getenv("HY4_FLASH_LOGITS_DIR") != nullptr);
        const bool try_vhead = sc.greedy() && !want_logits_dump && step.size() == 1 && n > 0;
        fo.greedy_argmax_out = try_vhead ? &vhead_toks : nullptr;
        fo.greedy_scores_out = try_vhead ? &vhead_scores : nullptr;
        if (want_phases) fo.timing = &pt;
        const auto t0 = std::chrono::steady_clock::now();
        if (!forward_prefill(path, g, pack, step, logits, err, fo)) {
            std::fprintf(stderr, "\nhy4_flash: %s\n", err.c_str());
            return 2;
        }
        fo.greedy_argmax_out = nullptr;
        fo.greedy_scores_out = nullptr;
        int64_t argmax = -1;
        double argmax_logit = 0.0;
        if (try_vhead && !vhead_toks.empty() && !vhead_scores.empty()) {
            if (!std::isfinite(vhead_scores.back())) {
                std::fprintf(stderr, "\nhy4_flash: the logits are not all finite at step %d\n", n);
                return 2;
            }
            argmax = (int64_t) vhead_toks.back();
            argmax_logit = (double) vhead_scores.back();
        } else {
            // The last prompt row predicts the next token.
            const std::size_t last =
                fo.logits_last_only ? 0 : (std::size_t) ((int64_t) step.size() - 1) * vocab;
            argmax = sampler.pick(logits.data() + last, vocab, history);
            if (argmax < 0) {
                std::fprintf(stderr, "\nhy4_flash: the logits are not all finite at step %d\n", n);
                return 2;
            }
            argmax_logit = (double) logits[last + (std::size_t) argmax];
            // Dump the entire logits row for each step so comparisons include non-argmax values.
            if (const char* dir = std::getenv("HY4_FLASH_LOGITS_DIR")) {
                char file[2048];
                std::snprintf(file, sizeof file, "%s/step-%03d.f32", dir, n);
                std::FILE* f = std::fopen(file, "wb");
                if (f == nullptr) {
                    std::fprintf(stderr, "\nhy4_flash: cannot write %s\n", file);
                    return 2;
                }
                const std::size_t wrote = std::fwrite(logits.data() + last, sizeof(float), (std::size_t) vocab, f);
                std::fclose(f);
                if (wrote != (std::size_t) vocab) {
                    std::fprintf(stderr, "\nhy4_flash: short write to %s\n", file);
                    return 2;
                }
            }
        }
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  token %-2d       %lld (logit %.4f, %d cached) %.2f ms (%.2f t/s)\n", n,
                    (long long) argmax, argmax_logit, cache.len, secs * 1e3,
                    secs > 0.0 ? 1.0 / secs : 0.0);
        // Refresh the memory report when the residency grows.
        if (dense.tier_filled != reported) {
            reported = dense.tier_filled;
            if (dense.host_bytes != 0)
                std::printf("  host tier      %.1f GiB of the expert range warmed into the page cache; a slice\n"
                            "                 then costs a memcpy, not a cold read\n",
                            (double) dense.host_bytes / (double) (1u << 30));
            std::printf("  expert tier    %.2f GiB on the card: %d of %d slots filled, of %d experts total\n",
                        (double) dense.tier_bytes / (double) (1u << 30), dense.tier_filled,
                        dense.tier_slots, n_moe * g.n_experts);
        }
        step_ms.push_back(secs * 1e3);
        if (n == 0) {
            // Exclude initial weight uploads from decode phase timing.
            const double w0 = pt.seen_wait, r0 = pt.seen_read, p0 = pt.seen_post;
            const long f0 = pt.seen_fetch;
            warm = PhaseTime{};
            pt = PhaseTime{};
            pt.seen_wait = w0; pt.seen_read = r0; pt.seen_post = p0; pt.seen_fetch = f0;
        } else {
            warm = pt;
        }
        std::fflush(stdout);
        std::fflush(stdout);
        produced.push_back((int32_t) argmax);
        history.push_back((int32_t) argmax);
        step.assign(1, (int32_t) argmax);   // from here on, one token at a time against the cache
        // AFTER it is recorded and its logits written: a stop token is a token the model produced, and the
        // comparison files are keyed by step, so dropping it would renumber every later capture.
        if (is_stop(argmax)) {
            std::printf("  stop           %lld ends the turn at step %d of %d\n", (long long) argmax, n,
                        max_new);
            break;
        }
    }

    if (dense.cpu_experts != 0)
        std::printf("  CPU experts    %llu misses computed on CPU; %.2f MiB result upload\n",
                    dense.cpu_experts, (double)dense.cpu_result_bytes/(1024.0*1024.0));
    if (dense.tier_hits + dense.tier_misses > 0) {
        const double n = (double) (dense.tier_hits + dense.tier_misses);
        std::printf("  tier hit rate  %.3f (%ld hits, %ld misses); H2D %.2f GiB, D2D %.2f GiB over the run\n",
                    (double) dense.tier_hits / n, dense.tier_hits, dense.tier_misses,
                    (double) dense.h2d_bytes / (double) (1u << 30),
                    (double) dense.d2d_bytes / (double) (1u << 30));
    }

    {   // S1 of the Engram I/O plan: what the row read costs, from the run being quoted
        double secs = 0.0;
        long steps = 0, requests = 0, recur = 0, distinct = 0;
        strata::hy4_flash::engram_read_cost(secs, steps, requests, recur, distinct);
        if (steps > 0) {
            std::printf("  engram rows    %.3f ms a token reading %ld rows a step (%.1f us a row)\n",
                        secs * 1e3 / (double) steps, requests / steps,
                        secs * 1e6 / (double) requests);
            if (distinct > 0)
                std::printf("                 %ld requests, %ld distinct, recurrence %.3f%s\n", requests,
                            distinct, (double) recur / (double) requests,
                            recur == 0 ? " (no row was ever asked for twice)" : "");
            else
                std::printf("                 STRATA_HY4_FLASH_ENGRAM_STATS=1 for the row recurrence rate\n");
        }
    }

    {
        double secs = 0.0, backlog = 0.0;
        long n = 0;
        strata::hy4_flash::latent_moe_route_sync_cost(secs, backlog, n);
        if (n > 0 && !step_ms.empty()) {
            const double t = (double) step_ms.size();
            std::printf("  route readback %ld drains a run: %.2f ms a token waiting on queued GPU work,\n"
                        "                 %.2f ms a token on the readback itself\n",
                        n, backlog * 1e3 / t, secs * 1e3 / t);
        }
    }

    // Report timing quantiles across decode steps.
    if (step_ms.size() > 1) {
        std::vector<double> w(step_ms.begin() + 1, step_ms.end());
        std::sort(w.begin(), w.end());
        const auto q = [&w](double f) {
            return w[(std::size_t) ((double) (w.size() - 1) * f + 0.5)];
        };
        std::printf("  warm decode    %zu steps: min %.2f  median %.2f  p90 %.2f ms  ->  %.2f t/s at the "
                    "median\n", w.size(), w.front(), q(0.5), q(0.9), 1000.0 / q(0.5));
        std::printf("  TTFT           %.0f ms (prefill of %zu tokens; expert startup reported separately)\n",
                    step_ms.front(), tokens.size());
    }

    if (want_phases) {
        // Warm only: step 0 reads every dense weight once and says nothing about a steady-state step.
        const PhaseTime& w = warm;
        const int n = w.passes > 0 ? w.passes : 1;
        const double parts = w.engram_read + w.engram_gpu + w.weights + w.attention + w.moe + w.dense_ffn +
                             w.head;
        struct Row { const char* name; double secs; } rows[] = {
            {"engram rows (file)", w.engram_read}, {"engram layer", w.engram_gpu},
            {"dense weights", w.weights},          {"attention", w.attention},
            {"moe (incl. fetch)", w.moe},          {"dense ffn", w.dense_ffn},
            {"output head", w.head},
        };
        // The cold chunk, named as such and never averaged with the warm ones.
        if (pf0_tokens > 0) {
            const double c = pf0.engram_read + pf0.engram_gpu + pf0.weights + pf0.attention + pf0.moe +
                             pf0.dense_ffn + pf0.head;
            std::fprintf(stderr, "\nper-phase WALL CLOCK of the FIRST prompt chunk, %ld tokens - this is the\n"
                                 "chunk that fills the dense residency, so `dense weights` here is a\n"
                                 "once-per-process upload reported per token:\n", pf0_tokens);
            struct CRow { const char* name; double secs; } crows[] = {
                {"engram rows (file)", pf0.engram_read}, {"engram layer", pf0.engram_gpu},
                {"dense weights", pf0.weights},          {"attention", pf0.attention},
                {"moe (incl. fetch)", pf0.moe},          {"dense ffn", pf0.dense_ffn},
                {"output head", pf0.head},
            };
            for (const CRow& r : crows)
                std::fprintf(stderr, "  %-22s %8.2f ms/token  %5.1f%%\n", r.name,
                             1e3 * r.secs / (double) pf0_tokens, c > 0 ? 100.0 * r.secs / c : 0.0);
            std::fprintf(stderr, "  %-22s %8.2f ms/token  (%.1f token/s)\n", "sum of phases",
                         1e3 * c / (double) pf0_tokens, c > 0 ? (double) pf0_tokens / c : 0.0);
            if (pf_tokens == 0)
                std::fprintf(stderr, "  (no warm chunk: this prompt had only one. Use a prompt longer than\n"
                                     "   two chunks to see the steady state.)\n");
        }
        if (pf_tokens > 0) {
            // THE PROMPT, per token of it. Not comparable to the warm rows below: a chunk processes `chunk`
            // tokens in one pass, and its first chunk also fills the dense residency.
            const double pparts = pf.engram_read + pf.engram_gpu + pf.weights + pf.attention + pf.moe +
                                  pf.dense_ffn + pf.head;
            struct PRow { const char* name; double secs; } prows[] = {
                {"engram rows (file)", pf.engram_read}, {"engram layer", pf.engram_gpu},
                {"dense weights", pf.weights},          {"attention", pf.attention},
                {"moe (incl. fetch)", pf.moe},          {"dense ffn", pf.dense_ffn},
                {"output head", pf.head},
            };
            std::fprintf(stderr, "\nper-phase WALL CLOCK of the WARM prompt chunks, %ld tokens in chunks\n"
                                 "of %d (the first chunk is reported above and excluded here):\n",
                         pf_tokens, chunk);
            for (const PRow& r : prows)
                std::fprintf(stderr, "  %-22s %8.2f ms/token  %5.1f%%\n", r.name,
                             1e3 * r.secs / (double) pf_tokens,
                             pparts > 0 ? 100.0 * r.secs / pparts : 0.0);
            std::fprintf(stderr, "  %-22s %8.2f ms/token  (%.1f token/s)\n", "sum of phases",
                         1e3 * pparts / (double) pf_tokens,
                         pparts > 0 ? (double) pf_tokens / pparts : 0.0);
        }
        std::fprintf(stderr, "\nper-phase WALL CLOCK, %d warm step(s), one token each:\n", n);
        for (const Row& r : rows)
            std::fprintf(stderr, "  %-22s %8.1f ms/token  %5.1f%%\n", r.name, 1e3 * r.secs / n,
                         parts > 0 ? 100.0 * r.secs / parts : 0.0);
        std::fprintf(stderr, "  %-22s %8.1f ms/token\n", "sum of phases", 1e3 * parts / n);
        if (w.fetches > 0) {
            const double per = 1e3 / (double) w.fetches;
            std::fprintf(stderr, "  of which the slice fetch, %ld of them a step:\n",
                         w.fetches / (long) n);
            std::fprintf(stderr, "    %-20s %8.1f ms/token  %6.3f ms each  (waiting on the GPU)\n",
                         "fetch: wait", 1e3 * w.fetch_wait / n, w.fetch_wait * per);
            std::fprintf(stderr, "    %-20s %8.1f ms/token  %6.3f ms each  (the file)\n",
                         "fetch: read", 1e3 * w.fetch_read / n, w.fetch_read * per);
            std::fprintf(stderr, "    %-20s %8.1f ms/token  %6.3f ms each  (enqueue)\n",
                         "fetch: enqueue", 1e3 * w.fetch_post / n, w.fetch_post * per);
        }
        std::fprintf(stderr, "  %-22s %8.1f ms/token  (the rest is the embedding, the hc_post chain and\n"
                             "                         the host-side setup each call repeats)\n",
                     "whole call", 1e3 * w.total / n);
    }

    {
        const auto fm2s = prefill_moe_v2_stats();
        const auto m2s = mat_v2_stats();
        const auto mlas = own::mla_hmma_legacy_stats();
        const auto vds = own::verify_dedup_stats();
        const auto b4s = own::bf16_gemv_r4_stats();
        const auto cs = cpu::fused_v2::dispatch_stats_snapshot();
        const auto dft = dfly_v2_telemetry();
        const auto v3t = forward_v3_telemetry();
        const auto miv2 = own::mla_indexer_v2_stats();
        const auto dph2 = own::dense_packed_hc_v2_stats();
        const auto ec2 = EngramRows::global_cache_v2_stats();
        const std::uint64_t saved_mib = forward_cache_complement_saved_bytes() >> 20;
        std::fprintf(stderr,
            "HY4_FLASH_V2_DISPATCH fm2_grp=%llu fm2_i8=%llu fm2_mxf=%llu fm2_q3k=%llu fm2_q2k=%llu "
            "fm2_dm16=%llu d_bf16=%llu d_w8a8=%llu d_w8blk=%llu dead_f16_skip=%llu leg_tc=%llu leg_mla=%llu "
            "vdedup_grp=%llu vdedup_gu=%llu vdedup_dn=%llu smem_iq=%llu bf16_r4=%llu bf16_wide=%llu "
            "cpu_gu_q=%llu cpu_vnni=%llu cpu_avx2=%llu cpu_dn=%llu cache_comp_saved_mib=%llu "
            "sam128k_q=%llu sam128k_h=%llu cost_lrn=%llu t1_sub=%llu t1_pub=%llu dev_hits_skip=%llu eng_skip=%llu "
            "mla_wr=%llu mla_fp8=%llu mla_q8p=%llu idx_tc2=%llu idx_rad=%llu idx_p2=%llu "
            "hc_pre2=%llu hc_red2=%llu hc_post2=%llu q8p_mv=%llu "
            "smoe16k=%llu smoe_mix=%llu smoe_cpu=%llu c4_pf=%llu pcie_g10=%llu l2_mib=%llu "
            "pin_embd=%llu out_q8=%llu q8p_t=%llu bf16_lm=%llu pdl_p=%llu async_rw=%llu ent_q=%llu zipf_w=%llu "
            "eng_c2_h=%llu eng_c2_m=%llu\n",
            (unsigned long long) fm2s.group_launches, (unsigned long long) fm2s.int8_gu_launches,
            (unsigned long long) fm2s.mxfp8_gu_launches, (unsigned long long) fm2s.q3k_folded_launches,
            (unsigned long long) fm2s.q2k_folded_launches, (unsigned long long) fm2s.combine_dm16_launches,
            (unsigned long long) m2s.bf16_direct_calls, (unsigned long long) m2s.w8a8_q8_calls,
            (unsigned long long) m2s.w8a8_arch_blocked, (unsigned long long) m2s.dead_f16_skipped,
            (unsigned long long) (fm2s.legacy_sm75_launches + fm2s.legacy_sm70_launches),
            (unsigned long long) (mlas.sm75_launches + mlas.sm70_launches),
            (unsigned long long) vds.group_calls, (unsigned long long) vds.gu_fused_calls,
            (unsigned long long) vds.down_calls, (unsigned long long) vds.smem_iq_calls,
            (unsigned long long) b4s.r4_calls, (unsigned long long) b4s.r4_wide_calls,
            (unsigned long long) cs.fused_gu_quant_calls, (unsigned long long) cs.fused_gu_vnni_hits,
            (unsigned long long) cs.fused_gu_avx2_hits, (unsigned long long) cs.fused_down_calls,
            (unsigned long long) saved_mib,
            (unsigned long long) dft.sam128k_queries, (unsigned long long) dft.sam128k_hits,
            (unsigned long long) dft.cost_learner_rounds,
            (unsigned long long) v3t.t1_submitted, (unsigned long long) v3t.t1_published,
            (unsigned long long) v3t.dev_hits_skip, (unsigned long long) v3t.engram_norm_skips,
            (unsigned long long) miv2.whole_row_mla_calls, (unsigned long long) miv2.fp8_mla_v2_calls,
            (unsigned long long) miv2.q8_planar_mla_calls, (unsigned long long) miv2.tc_score_bf16_calls,
            (unsigned long long) miv2.radix_topk_calls, (unsigned long long) miv2.fused_pool_multi_calls,
            (unsigned long long) dph2.hc_pre_v2_calls, (unsigned long long) dph2.r4_mmvq_calls,
            (unsigned long long) dph2.hc_post_v2_calls, (unsigned long long) dph2.q8_packed_calls,
            (unsigned long long) v3t.super_moe_16k_calls, (unsigned long long) v3t.super_moe_mixed_calls,
            (unsigned long long) v3t.super_moe_cpu_tail_experts, (unsigned long long) v3t.c4_l3_prefetches,
            (unsigned long long) v3t.pcie_probe_gbps_x10, (unsigned long long) v3t.l2_persist_mib_active,
            (unsigned long long) v3t.host_pinned_embd_active, (unsigned long long) v3t.output_q8_active,
            (unsigned long long) v3t.dense_q8_packed_tensors, (unsigned long long) v3t.bf16_lm_state_saved_mib,
            (unsigned long long) v3t.resident_pdl_passes, (unsigned long long) v3t.dfly_async_rewinds,
            (unsigned long long) v3t.entropy_quota_layers, (unsigned long long) v3t.zipf_warm_experts,
            (unsigned long long) ec2.hits, (unsigned long long) ec2.misses);
        {
            const auto c7s = vmm_kv::stats();
            const auto c8s = dfly_cond::stats();
            const auto c9s = sm120_moe::stats();
            const auto c10s = own::overlapped_moe_v2_stats();
            const auto c11s = own::wide_verify_w32_stats();
            std::fprintf(stderr,
                "HY4_FLASH_C7_C11_DISPATCH c7_vmm=%llu c7_grow=%llu c7_reclaim_mib=%llu c7_fp8=%llu "
                "c8_gpu_ver=%llu c8_d2h_saved_mib=%llu c8_c13_if=%llu c8_cond=%llu "
                "c9_ws_gu=%llu c9_ws_dn=%llu c9_fp4=%llu c9_l2_pins=%llu c9_l2_mib=%llu "
                "c10_zd_t0=%llu c10_ov2=%llu "
                "c11_w32_moe=%llu c11_w32_lg=%llu c11_w32_acc=%llu c11_w32_tok=%llu\n",
                (unsigned long long) c7s.arenas_vmm_active, (unsigned long long) c7s.vmm_grows,
                (unsigned long long) (c7s.reclaimed_vram_bytes >> 20), (unsigned long long) c7s.fp8_attend_calls,
                (unsigned long long) c8s.gpu_greedy_verify_rounds,
                (unsigned long long) (c8s.d2h_logits_bytes_saved >> 20),
                (unsigned long long) c8s.cuda13_if_captures, (unsigned long long) c8s.cond_graph_launches,
                (unsigned long long) c9s.tma_ws_gu_calls, (unsigned long long) c9s.tma_ws_down_calls,
                (unsigned long long) (c9s.mxfp4_tc_calls + c9s.nvfp4_tc_calls),
                (unsigned long long) c9s.l2_pin_calls, (unsigned long long) (c9s.l2_pinned_bytes >> 20),
                (unsigned long long) c10s.zero_doorbell_tier0_layers, (unsigned long long) c10s.layers_launched,
                (unsigned long long) c11s.wide_moe_calls, (unsigned long long) c11s.wide_logits_calls,
                (unsigned long long) c11s.wide_accept_calls, (unsigned long long) c11s.total_wide_tokens);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            const auto s86 = ampere_sm86::stats();
            const auto s89 = ada_fp8::stats();
            const auto svh = own::vhead_bitplane_stats();
            const auto ssl = own::slab_tierpool_v2_stats();
            const auto slm = fused_moe_legacy_v2::stats();
            const auto sli = own::indexer_hmma_legacy_stats();
            const auto sp1m = pgemm::pascal_dp4a_moe_stats();
            const auto sp1d = own::pascal_sm61_decode_mla_stats();
            const auto sp0  = sm60::pascal_sm60_hfma2_stats();
            std::fprintf(stderr,
                "HY4_FLASH_PB_DISPATCH sm86_moe_gu=%llu sm86_moe_dn=%llu pb_q8_gemm=%llu "
                "ada_fp8_f32=%llu ada_fp8_f16=%llu ada_l2_pins=%llu ada_l2_mib=%llu "
                "vhead_calls=%llu vhead_toks=%llu "
                "slab_layers=%llu slab_res=%llu slab_miss=%llu slab_h2d_mib=%llu fetch_pulls=%llu fetch_hits=%llu "
                "leg_moe_70=%llu leg_moe_75=%llu leg_bf16=%llu leg_idx_70=%llu leg_idx_75=%llu leg_idx_2s=%llu "
                "p61_moe=%llu p61_q8=%llu p61_bf16=%llu p61_mv=%llu p61_mla=%llu "
                "p60_gemm=%llu p60_fp16=%llu p60_mv=%llu p60_mla=%llu\n",
                (unsigned long long) s86.moe_gu_launches, (unsigned long long) s86.moe_down_launches,
                (unsigned long long) s86.dense_q8_gemm_calls,
                (unsigned long long) s89.dense_fp8_f32acc_calls, (unsigned long long) s89.dense_fp8_f16acc_calls,
                (unsigned long long) s89.l2_pin_calls, (unsigned long long) (s89.l2_pinned_bytes >> 20),
                (unsigned long long) svh.calls, (unsigned long long) svh.tokens_scored,
                (unsigned long long) ssl.slab_layers_run, (unsigned long long) ssl.slab_resident_bound,
                (unsigned long long) ssl.slab_misses_streamed, (unsigned long long) (ssl.slab_bytes_h2d >> 20),
                (unsigned long long) ssl.fetch_graph_pulls, (unsigned long long) ssl.fetch_all_hit_skips,
                (unsigned long long) slm.sm70_gu_launches, (unsigned long long) slm.sm75_gu_launches,
                (unsigned long long) slm.bf16_batched_gemms,
                (unsigned long long) sli.sm70_hmma_calls, (unsigned long long) sli.sm75_hmma_calls,
                (unsigned long long) sli.two_stage_calls,
                (unsigned long long) sp1m.moe_launches, (unsigned long long) sp1m.dense_q8_launches,
                (unsigned long long) sp1m.bf16_sgemm_launches,
                (unsigned long long) (sp1d.mmvq_launches + sp1d.mmvq_pair_launches + sp1d.mmvq_grouped_launches),
                (unsigned long long) sp1d.mla_partial_launches,
                (unsigned long long) sp0.gemm_launches, (unsigned long long) sp0.fp16_cublas_launches,
                (unsigned long long) sp0.mmvq_launches, (unsigned long long) sp0.mla_partial_launches);
            const auto idxs = indexer_stats();
            const auto kv3s = kv_resident_3zone_stats();
            const auto dv3s = dfly_turbo_v3_stats();
            const auto smv3 = own::sm120_v3_stats();
            std::fprintf(stderr,
                "HY4_FLASH_WAVE23_DISPATCH idx_cert132=%llu kv3z_gather=%llu kv3z_dfly_slab=%llu "
                "kv3z_vram_rows=%llu kv3z_pcie_rows=%llu kv_ssd_wr=%llu kv_ssd_rd=%llu "
                "dfly_lm2bit=%llu hc_trans_v2=%llu sm86_xor_mla=%llu dfly_t_cal=%llu "
                "w32_moe=%llu w32_tok=%llu sm120_v3_xl=%llu sm120_v3_tok=%llu pin_embd=%llu\n",
                (unsigned long long) idxs.cert132_hits,
                (unsigned long long) kv3s.gather_calls,
                (unsigned long long) kv3s.dfly_slab_hits,
                (unsigned long long) kv3s.l0_l1_vram_rows,
                (unsigned long long) kv3s.pcie_gather_rows,
                (unsigned long long) kv3s.ssd_pages_written,
                (unsigned long long) kv3s.ssd_pages_fetched,
                (unsigned long long) dv3s.lm2bit_rounds,
                (unsigned long long) dph2.hc_transition_v2_calls,
                (unsigned long long) miv2.sm86_xor_mla_calls,
                (unsigned long long) dft.t_cal_updates,
                (unsigned long long) c11s.wide_moe_calls,
                (unsigned long long) c11s.total_wide_tokens,
                (unsigned long long) smv3.xl_moe_calls,
                (unsigned long long) smv3.xl_moe_tokens,
                (unsigned long long) v3t.host_pinned_embd_active);
            const auto l8s = lm8k::layer_major_8k_stats();
            const auto sds = selective_dense_pp::stats();
            std::fprintf(stderr,
                "HY4_FLASH_PP_TURBO_DISPATCH lm8k_pipes=%llu lm8k_layers=%llu lm8k_toks=%llu "
                "lm8k_res=%llu lm8k_cold=%llu lm8k_slabs=%llu lm8k_ov=%llu lm8k_xlpf=%llu lm8k_sbreuse=%llu "
                "lm8k_h2d_mib=%llu lm8k_saved_h2d_mib=%llu lm8k_avoided_d2d_mib=%llu "
                "sel_fast=%llu sel_exact=%llu sel_sm120_lt=%llu sel_sm120_nat=%llu sel_sm89_fp8=%llu "
                "sel_sm86_i8=%llu sel_sm86_w8blk=%llu sel_gb10_blk=%llu sel_act_q=%llu sel_act_reuse=%llu "
                "unabsorbed_swa=%llu\n",
                (unsigned long long) l8s.pipes_initialized, (unsigned long long) l8s.layers_executed,
                (unsigned long long) l8s.tokens_processed, (unsigned long long) l8s.resident_experts_bound,
                (unsigned long long) l8s.cold_experts_streamed, (unsigned long long) l8s.cold_slabs_launched,
                (unsigned long long) l8s.attn_overlapped_slabs, (unsigned long long) l8s.cross_layer_prefetches,
                (unsigned long long) l8s.subbatch_reuses, (unsigned long long) (l8s.bytes_h2d_actual >> 20),
                (unsigned long long) (l8s.bytes_h2d_saved_1pass >> 20), (unsigned long long) (l8s.bytes_d2d_avoided >> 20),
                (unsigned long long) sds.classified_fast_calls, (unsigned long long) sds.classified_exact_calls,
                (unsigned long long) sds.sm120_mxfp8_lt_calls, (unsigned long long) sds.sm120_mxfp8_native_calls,
                (unsigned long long) sds.sm89_fp8_calls, (unsigned long long) sds.sm86_block32_i8_calls,
                (unsigned long long) sds.sm86_w8a8_blocked, (unsigned long long) sds.gb10_blocked,
                (unsigned long long) sds.act_quant_calls, (unsigned long long) sds.act_quant_reused,
                (unsigned long long) sds.unabsorbed_swa_calls);
#endif
        }
        if (!fo.expert_stats_out_path.empty()) {
            std::string serr;
            if (!forward_expert_stats_dump(dense, fo.expert_stats_out_path, serr))
                std::fprintf(stderr, "hy4_flash: --expert-stats-out failed: %s\n", serr.c_str());
        }
    }
    std::printf("  generated     ");
    for (int32_t t : produced) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "\nhy4_flash: %zu token(s) generated against a latent KV cache.\n", produced.size());
    return 0;
}
}  // namespace

}  // namespace strata::hy4_flash
