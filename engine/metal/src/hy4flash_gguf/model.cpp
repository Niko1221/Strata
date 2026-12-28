// engine/metal/src/hy4flash_gguf/model.cpp - see model.h.
#include "model.h"

#include "engine/sysmem.h"
#include "own_quant.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace strata::hy4_flash {

namespace {

constexpr const char* kExpertRoles[3] = {"gate", "up", "down"};

/// What `ExpertStream::load_dense` will put in the buffer, from the header alone.  Its packing is the contract:
/// one tensor after another, each start rounded up to 256 B, and the whole buffer to a 16 KiB page.  Knowing it
/// here is what lets `--dry-run` state the resident bytes without reading 8 GB (and what the loader test checks
/// against the GGUF header probe).
uint64_t plan_dense(const Model& m, int32_t* n_tensors) {
    uint64_t total = 0;
    int32_t n = 0;
    for (const auto& kv : m.tensors.tensors) {
        const gguf::Tensor& t = kv.second;
        if (t.name.find("_exps") != std::string::npos) continue;
        if (t.name == "per_layer_token_embd.weight") continue;
        if (std::find(m.skipped.begin(), m.skipped.end(), t.name) != m.skipped.end()) continue;
        total += (t.bytes + 255) / 256 * 256;
        ++n;
    }
    *n_tensors = n;
    return total;
}

std::string sibling_ngram_path(const std::string& shard1) {
    const size_t slash = shard1.find_last_of("/\\");
    return slash == std::string::npos ? std::string("ngram.gguf") : shard1.substr(0, slash + 1) + "ngram.gguf";
}

bool regular_file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

}  // namespace

std::string open(Model& m, const std::string& shard1, int32_t max_context, bool with_mtp,
                 const std::string& engram_override, bool no_engram) {
    m.shard1_path = shard1;
    m.no_engram = no_engram;
    m.max_context = max_context;
    m.with_mtp = with_mtp;
    m.engram_path.clear();
    m.engram_offset = 0;
    m.engram_rows = 0;
    m.engram_type = 0;
    m.engram_row_bytes = 0;

    // ---- the geometry, from trunk metadata + Engram table TensorInfo (from --engram override, a numbered
    // shard, or an automatic sibling ngram.gguf beside a single-file trunk; suppressed when --no-engram is set).
    try {
        const GgufModel model = GgufModel::open(shard1);
        const GgufFile& meta = model.meta();
        const std::string guard = check_architecture(meta);
        if (!guard.empty()) return guard;

        std::unique_ptr<GgufFile> sidecar_engram;
        const TensorInfo* engram = nullptr;
        uint64_t engram_data_start = 0;

        if (!no_engram) {
            if (!engram_override.empty()) {
                sidecar_engram = std::make_unique<GgufFile>(engram_override);
                engram = sidecar_engram->find("per_layer_token_embd.weight");
                if (engram == nullptr)
                    return "per_layer_token_embd.weight is not in --engram file " + engram_override;
                m.engram_path = engram_override;
                engram_data_start = sidecar_engram->data_start();
            } else {
                std::size_t shard = 0;
                engram = model.find("per_layer_token_embd.weight", &shard);
                if (engram != nullptr) {
                    m.engram_path = model.shard(shard).path();
                    engram_data_start = model.shard(shard).data_start();
                } else {
                    const std::string sib = sibling_ngram_path(shard1);
                    if (!regular_file_exists(sib))
                        return "per_layer_token_embd.weight is in none of the shards and no sibling " + sib +
                               " was found (pass --engram PATH, place ngram.gguf beside the model, or pass --no-engram)";
                    sidecar_engram = std::make_unique<GgufFile>(sib);
                    engram = sidecar_engram->find("per_layer_token_embd.weight");
                    if (engram == nullptr)
                        return "sibling " + sib + " does not hold per_layer_token_embd.weight";
                    m.engram_path = sib;
                    engram_data_start = sidecar_engram->data_start();
                }
            }
            // Where the table really starts in that file.  `TensorInfo::offset` is relative to its OWN shard's data
            // start, which is what `PleReader` (and so `EngramRows`) needs as an absolute file offset.
            m.engram_offset = engram_data_start + engram->offset;
            m.engram_rows = engram->shape.size() > 1 ? engram->shape[1] : 0;
            m.engram_type = engram->type;
        }
        const std::string err = hy4_flash::read_geometry(meta, m.geo, max_context, engram);
        if (!err.empty()) return err;
        m.engram_row_bytes = no_engram ? 0u : m.geo.engram_row_bytes;
    } catch (const std::exception& e) {
        return e.what();
    }

    // ---- shard 1's tensor offsets.  Shard 2 is never opened with this reader (model.h).
    std::string err;
    if (!m.tensors.open(shard1, err)) return err;

    // ---- the skip list: the MTP block's tensors.  By block number from the geometry, not by the literal
    // "blk.42", so the MTP switch lives in one place.
    m.skipped.clear();
    for (int32_t b = m.geo.trunk_blocks; b < m.geo.block_count && !with_mtp; ++b) {
        const std::string prefix = "blk." + std::to_string(b) + ".";
        for (const auto& kv : m.tensors.tensors)
            if (kv.first.compare(0, prefix.size(), prefix) == 0) m.skipped.push_back(kv.first);
    }
    // ---- read from the file instead of resident (model.h on_file): offsets recorded NOW, before load_dense zeroes
    // a skipped tensor's offset
    m.on_file.clear();
    auto to_file = [&](const gguf::Tensor& t) {
        m.on_file[t.name] = t.offset;
        if (std::find(m.skipped.begin(), m.skipped.end(), t.name) == m.skipped.end()) m.skipped.push_back(t.name);
    };
    const char* er = std::getenv("HY4_FLASH_EMBD_RESIDENT");
    const double phys_bytes = metal_engine::sys_phys();
    const bool embd_resident = (er != nullptr && *er != '\0') ? (std::atoi(er) != 0) : (phys_bytes >= 48.0 * 1e9);
    if (!embd_resident)
        if (const gguf::Tensor* te = m.tensors.find("token_embd.weight")) to_file(*te);
    const char* mq = std::getenv("HY4_FLASH_MTP_QUANT");
    if (with_mtp && (mq == nullptr || std::strcmp(mq, "bf16") != 0))
        for (int32_t b = m.geo.trunk_blocks; b < m.geo.block_count; ++b) {
            const std::string prefix = "blk." + std::to_string(b) + ".";
            for (const auto& kv : m.tensors.tensors)
                if (kv.first.compare(0, prefix.size(), prefix) == 0 && kv.second.type == 30 &&
                    kv.second.shape.size() >= 2 && kv.first.find("_exps") == std::string::npos)
                    to_file(kv.second);
        }

    // ---- the expert table, built BEFORE load_dense (model.h: it rewrites offsets).  One entry per ordinal,
    // including the MTP block's, which decode never reads but whose slices are wanted in the report.
    m.experts.assign((std::size_t) m.geo.n_expert_ordinals(), ExpertSlices{});
    for (const hy4_flash::LayerSpec& s : m.geo.layers) {
        if (s.expert_ordinal < 0) continue;
        ExpertSlices e;
        e.ordinal = s.expert_ordinal;
        e.block_id = s.block_id;
        for (int r = 0; r < 3; ++r) {
            const std::string name =
                "blk." + std::to_string(s.block_id) + ".ffn_" + kExpertRoles[r] + "_exps.weight";
            const gguf::Tensor* t = m.tensors.find(name);
            if (t == nullptr) return name + " is not in " + shard1;
            // GGUF order: [in, out, expert], so the expert count is the last dimension and one expert's bytes
            // are the tensor's divided by it.  A 2-D expert tensor would mean a model of another shape.
            if (t->shape.size() != 3 || t->shape[2] == 0)
                return name + " is not [in, out, expert]; this model stores one matrix per expert";
            if (t->shape[2] != (uint64_t) m.geo.n_experts)
                return name + " holds " + std::to_string(t->shape[2]) + " experts, but expert_count is " +
                       std::to_string(m.geo.n_experts);
            e.off[r] = t->offset;
            e.stride[r] = t->bytes / t->shape[2];
            e.type[r] = t->type;
            e.n_experts = (int32_t) t->shape[2];
        }
        m.experts[(std::size_t) s.expert_ordinal] = e;
    }
    for (std::size_t i = 0; i < m.experts.size(); ++i)
        if (m.experts[i].ordinal < 0)
            return "expert ordinal " + std::to_string(i) + " has no block; the geometry and the tensors disagree";

    m.dense_plan_bytes = plan_dense(m, &m.dense_plan_tensors);
    return {};
}

bool Model::tensor_bytes(const std::string& name, uint64_t at, uint64_t len, void* dst) const {
    const auto it = on_file.find(name);
    if (it != on_file.end()) return stream.read(dst, len, it->second + at);
    const gguf::Tensor* t = find(name);
    if (t == nullptr || dense.ptr == nullptr) return false;
    std::memcpy(dst, (const uint8_t*) dense.ptr + t->offset + at, (size_t) len);
    return true;
}

// Returns dense Q8 quantization mode:
//   0 = OFF (keep native BF16)
//   1 = Full non-critical BF16->Q8_0 (tight-RAM < 52 GB fallback)
//   2 = Selective Tier-1 (keeps blk.0.*, hc_*, router, q_a, kv_a, indexer, engram, output, embd in BF16)
//   3 = Selective Tier-2 (also keeps attn_k_b / attn_v_b in BF16; quantizes ONLY large dense projections)
int dense_q8_mode(const Model& m) {
    if (const char* e = std::getenv("STRATA_METAL_DENSE_Q8"); e != nullptr && *e != '\0')
        return std::atoi(e);
    // Tight-RAM Macs (< 52 GiB physical, e.g. 32/36/48 GB): quantize non-critical BF16 dense trunk projections to
    // Q8_0 at load time to reclaim ~4.7 GiB for hot Zipf experts. Keep >= 52 GB Macs in native BF16 unless X6 passes KLD gate.
    const double phys = metal_engine::sys_phys();
    return (phys > 0.0 && phys < 52.0e9 && m.dense_plan_bytes > (6ull << 30)) ? 1 : 0;
}

bool should_quant_dense_bf16(const Model& m) {
    return dense_q8_mode(m) > 0;
}

// Strict FP32/BF16 keep list (matching PR #50903 _keep_in_fp32_modules_strict + enable_lm_head_fp32):
// never quantize lm_head, router gate, hyper-connections, attention sinks, indexer key_compressor, or Engram.
// Modes 2/3 additionally keep sensitive early/latent projections in exact BF16 (X6).
bool dense_q8_eligible(const gguf::Tensor& t, int mode = 1) {
    if (mode <= 0) return false;
    if (t.type != hy4q::BF16 || t.shape.size() < 2) return false;
    if (t.shape[0] < 64 || (t.shape[0] % 32) != 0) return false;
    const std::string& n = t.name;
    if (n == "output.weight" || n == "token_embd.weight") return false;
    if (n.find("ffn_gate_inp") != std::string::npos) return false;
    if (n.find("hc_") != std::string::npos || n.find("_hc") != std::string::npos) return false;
    if (n.find("sinks") != std::string::npos) return false;
    if (n.find("idx_") != std::string::npos || n.find("indexer") != std::string::npos) return false;
    if (n.find("engram") != std::string::npos) return false;
    if (mode >= 2) {
        // Keep block 0 (dense layer 0) and low-rank MLA/Q compression projections in exact BF16
        if (n.compare(0, 6, "blk.0.") == 0) return false;
        if (n.find("attn_q_a") != std::string::npos) return false;
        if (n.find("attn_kv_a") != std::string::npos) return false;
    }
    if (mode >= 3) {
        // Also keep per-head MLA k_b / v_b in exact BF16 (compress ONLY large attn_q_b/gate/output + shared/routed dense FFN)
        if (n.find("attn_k_b") != std::string::npos || n.find("attn_v_b") != std::string::npos) return false;
    }
    return true;
}

std::string load_dense(Model& m, mtl::Context& cx) {
    std::string err;
    if (!m.stream.open_file(m.shard1_path, err)) return err;
    const auto t0 = std::chrono::steady_clock::now();
    const int q8_mode = dense_q8_mode(m);
    const bool want_q8 = q8_mode > 0;
    const bool v2_disabled =
        (std::getenv("HY4_FLASH_V2_GPU_ROUTE") != nullptr && std::atoi(std::getenv("HY4_FLASH_V2_GPU_ROUTE")) == 0) ||
        (std::getenv("HY4_FLASH_V2_MOE16") != nullptr && std::atoi(std::getenv("HY4_FLASH_V2_MOE16")) == 0);
    // X10: Context-scaled UMA overhead (includes exact KV + indexer + dense_pooled bytes for max_context)
    // X4:  Excludes unused blk.>=trunk_blocks MTP block (~7.5 GB) from resident fit when !m.with_mtp!
    int32_t n_sparse = 0;
    for (int32_t b = 0; b < m.geo.trunk_blocks; ++b)
        if (m.geo.block(b).attention != hy4_flash::Attention::Sliding) ++n_sparse;
    const uint32_t swa_ring = (uint32_t) (m.geo.sliding_window + 16);
    const double overhead_gb = v2::ResidentUmaArena::compute_resident_overhead_gb(
        m.max_context, m.geo.trunk_blocks, n_sparse, m.geo.kv_lora_rank, m.geo.rope_dim,
        m.geo.idx_key_dim, m.geo.idx_kpool, 2u, swa_ring, true);
    const bool want_resident =
        !v2_disabled && v2::ResidentUmaArena::fits_resident(m.tensors, cx, overhead_gb, m.geo.trunk_blocks, m.with_mtp);
    m.resident_uma = false;
    m.dense_is_q8 = false;

    if (want_resident) {
        std::string uma_err;
        if (m.uma_arena.map_zero_copy(m.tensors, cx, uma_err, false, m.geo.trunk_blocks, m.with_mtp)) {
            m.resident_uma = true;
            m.dense = m.uma_arena.weights();
            // Zero-copy mmap already holds token_embd.weight in unified memory at its original GGUF offset.
            m.on_file.erase("token_embd.weight");
            m.dense_bytes = m.dense_plan_bytes;
            m.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "strata_hy4_flash_metal: ResidentUmaArena zero-copy mmap active (%.2f GiB, %zu chunk(s), overhead=%.2f GiB, %.2f s, 0 arena copy)\n",
                         (double) m.uma_arena.mapped_bytes() / (double) (1ull << 30), m.uma_arena.n_chunks(),
                         overhead_gb, m.load_s);
            if (!want_q8) return {};
            // Optional Q8 dense packing on top of zero-copy resident UMA experts (leaves routed experts zero-copy in uma_arena!).
            struct RepackItem {
                gguf::Tensor* t;
                uint64_t old_off;
                uint64_t new_off;
                uint64_t new_bytes;
                bool quant_q8;
            };
            std::vector<RepackItem> items;
            uint64_t new_total = 0;
            int n_q = 0;
            uint64_t saved = 0;
            for (auto& kv : m.tensors.tensors) {
                gguf::Tensor& t = kv.second;
                if (t.name.find("_exps") != std::string::npos) continue;
                if (t.name == "per_layer_token_embd.weight") continue;
                if (t.name != "token_embd.weight" &&
                    std::find(m.skipped.begin(), m.skipped.end(), t.name) != m.skipped.end())
                    continue;
                const bool q8 = dense_q8_eligible(t, q8_mode);
                uint64_t nb = t.bytes;
                if (q8) {
                    uint64_t rows = 1;
                    for (size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
                    nb = (uint64_t) hy4q::row_bytes(hy4q::Q8_0, (size_t) t.shape[0]) * rows;
                    if (t.bytes > nb) saved += (t.bytes - nb);
                    ++n_q;
                }
                new_total = (new_total + 255ull) & ~255ull;
                items.push_back({&t, t.offset, new_total, nb, q8});
                new_total += nb;
            }
            if (n_q > 0 && saved > (64ull << 20)) {
                const uint64_t alloc_bytes = (new_total + 16383ull) & ~16383ull;
                mtl::Buffer packed = cx.alloc((size_t) alloc_bytes);
                const uint8_t* src_base = (const uint8_t*) m.tensors.map;
                uint8_t* dst_base = (uint8_t*) packed.ptr;
                const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
                for (const RepackItem& it : items) {
                    if (!it.quant_q8) {
                        std::memcpy(dst_base + it.new_off, src_base + it.old_off, (size_t) it.new_bytes);
                    } else {
                        const size_t n_in = (size_t) it.t->shape[0];
                        size_t rows = 1;
                        for (size_t i = 1; i < it.t->shape.size(); ++i) rows *= (size_t) it.t->shape[i];
                        const size_t q8_rb = hy4q::row_bytes(hy4q::Q8_0, n_in);
                        const uint16_t* sbf = (const uint16_t*) (src_base + it.old_off);
                        uint8_t* dq8 = dst_base + it.new_off;
                        const unsigned nt = (unsigned) std::min<size_t>(hw, rows);
                        std::vector<std::thread> th;
                        th.reserve(nt);
                        for (unsigned tid = 0; tid < nt; ++tid) {
                            const size_t r0 = tid * rows / nt, r1 = (tid + 1) * rows / nt;
                            th.emplace_back([&, r0, r1] {
                                std::vector<float> tmp(n_in);
                                for (size_t r = r0; r < r1; ++r) {
                                    const uint16_t* sr = sbf + r * n_in;
                                    for (size_t c = 0; c < n_in; ++c) tmp[c] = hy4q::bf16_to_f32(sr[c]);
                                    hy4q::quantize_q8_0(tmp.data(), n_in, dq8 + r * q8_rb);
                                }
                            });
                        }
                        for (auto& x : th) x.join();
                        it.t->type = hy4q::Q8_0;
                        it.t->bytes = it.new_bytes;
                    }
                    it.t->offset = it.new_off;
                }
                m.dense = std::move(packed);
                m.dense_bytes = new_total;
                m.dense_is_q8 = true;
                m.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr,
                             "strata_hy4_flash_metal: UMA BF16->Q8_0 dense packing (%d tensors): %.2f -> %.2f GiB (saved %.2f GiB, %.2f s)\n",
                             n_q, (double) m.dense_plan_bytes / (double) (1ull << 30),
                             (double) m.dense_bytes / (double) (1ull << 30),
                             (double) saved / (double) (1ull << 30), m.load_s);
            }
            return {};
        } else {
            std::fprintf(stderr, "strata_hy4_flash_metal: ResidentUmaArena fallback to streaming (%s)\n",
                         uma_err.c_str());
        }
    }

    if (!m.stream.load_dense(m.tensors, cx, m.skipped, m.dense, err)) return err;
    m.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    m.dense_bytes = m.dense_plan_bytes;
    if (m.dense.bytes < m.dense_bytes)
        return "the dense buffer is " + std::to_string(m.dense.bytes) + " B, less than the " +
               std::to_string(m.dense_bytes) + " B the header planned";

    if (want_q8) {
        // Repack m.dense into a tighter buffer with eligible BF16 dense matrices quantized to Q8_0 (preserving
        // lm_head, router, hc_*, sinks, key_compressor, and all 1D/F32 tensors untouched).
        struct RepackItem {
            gguf::Tensor* t;
            uint64_t old_off;
            uint64_t new_off;
            uint64_t new_bytes;
            bool quant_q8;
        };
        std::vector<RepackItem> items;
        uint64_t new_total = 0;
        int n_q = 0;
        uint64_t saved = 0;
        for (auto& kv : m.tensors.tensors) {
            gguf::Tensor& t = kv.second;
            if (t.name.find("_exps") != std::string::npos) continue;
            if (t.name == "per_layer_token_embd.weight") continue;
            if (std::find(m.skipped.begin(), m.skipped.end(), t.name) != m.skipped.end()) continue;
            const bool q8 = dense_q8_eligible(t, q8_mode);
            uint64_t nb = t.bytes;
            if (q8) {
                uint64_t rows = 1;
                for (size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
                nb = (uint64_t) hy4q::row_bytes(hy4q::Q8_0, (size_t) t.shape[0]) * rows;
                if (t.bytes > nb) saved += (t.bytes - nb);
                ++n_q;
            }
            new_total = (new_total + 255ull) & ~255ull;
            items.push_back({&t, t.offset, new_total, nb, q8});
            new_total += nb;
        }
        if (n_q > 0 && saved > (64ull << 20)) {
            const uint64_t alloc_bytes = (new_total + 16383ull) & ~16383ull;
            mtl::Buffer packed = cx.alloc((size_t) alloc_bytes);
            const uint8_t* src_base = (const uint8_t*) m.dense.ptr;
            uint8_t* dst_base = (uint8_t*) packed.ptr;
            const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
            for (const RepackItem& it : items) {
                if (!it.quant_q8) {
                    std::memcpy(dst_base + it.new_off, src_base + it.old_off, (size_t) it.new_bytes);
                } else {
                    const size_t n_in = (size_t) it.t->shape[0];
                    size_t rows = 1;
                    for (size_t i = 1; i < it.t->shape.size(); ++i) rows *= (size_t) it.t->shape[i];
                    const size_t q8_rb = hy4q::row_bytes(hy4q::Q8_0, n_in);
                    const uint16_t* sbf = (const uint16_t*) (src_base + it.old_off);
                    uint8_t* dq8 = dst_base + it.new_off;
                    const unsigned nt = (unsigned) std::min<size_t>(hw, rows);
                    std::vector<std::thread> th;
                    th.reserve(nt);
                    for (unsigned tid = 0; tid < nt; ++tid) {
                        const size_t r0 = tid * rows / nt, r1 = (tid + 1) * rows / nt;
                        th.emplace_back([&, r0, r1] {
                            std::vector<float> tmp(n_in);
                            for (size_t r = r0; r < r1; ++r) {
                                const uint16_t* sr = sbf + r * n_in;
                                for (size_t c = 0; c < n_in; ++c) tmp[c] = hy4q::bf16_to_f32(sr[c]);
                                hy4q::quantize_q8_0(tmp.data(), n_in, dq8 + r * q8_rb);
                            }
                        });
                    }
                    for (auto& x : th) x.join();
                    it.t->type = hy4q::Q8_0;
                    it.t->bytes = it.new_bytes;
                }
                it.t->offset = it.new_off;
            }
            m.dense = std::move(packed);
            m.dense_bytes = new_total;
            m.dense_is_q8 = true;
            std::fprintf(stderr,
                         "strata_hy4_flash_metal: tight-RAM BF16->Q8_0 dense quantization (%d tensors): %.2f -> %.2f GiB (freed %.2f GiB for hot experts)\n",
                         n_q, (double) m.dense_plan_bytes / (double) (1ull << 30),
                         (double) m.dense_bytes / (double) (1ull << 30),
                         (double) saved / (double) (1ull << 30));
        }
    }
    return {};
}

std::string describe(const Model& m) {
    std::string out = hy4_flash::describe(m.geo);
    char b[1024];
    char eng_line[512];
    if (m.no_engram) {
        std::snprintf(eng_line, sizeof eng_line, "disabled (--no-engram)");
    } else {
        std::snprintf(eng_line, sizeof eng_line, "%s (%s, %u B/row)", m.engram_path.c_str(),
                      hy4q::type_name((int) m.engram_type), m.engram_row_bytes);
    }
    std::snprintf(b, sizeof b,
                  "\n  shard 1        %s\n"
                  "  engram shard   %s\n"
                  "  dense          %d tensors, %" PRIu64 " B = %.4f GiB resident (%zu of the MTP block left out)\n"
                  "  experts        %zu ordinals, %d per block",
                  m.shard1_path.c_str(), eng_line, m.dense_plan_tensors, m.dense_plan_bytes,
                  (double) m.dense_plan_bytes / (double) (1ull << 30), m.skipped.size(), m.experts.size(),
                  m.geo.n_experts);
    out += b;
    // The expert types per ordinal, as runs: 22 blocks store gate/up as Q3_K and 19 as Q4_K, and which is
    // which is the thing a kernel dispatch has to get right.
    std::size_t i = 0;
    while (i < m.experts.size()) {
        std::size_t j = i;
        while (j + 1 < m.experts.size() && m.experts[j + 1].type[kGate] == m.experts[i].type[kGate] &&
               m.experts[j + 1].type[kUp] == m.experts[i].type[kUp] &&
               m.experts[j + 1].type[kDown] == m.experts[i].type[kDown])
            ++j;
        std::snprintf(b, sizeof b, "\n                 ordinal %2zu-%2zu (block %d-%d): gate %s, up %s, down %s", i, j,
                      m.experts[i].block_id, m.experts[j].block_id, hy4q::type_name(m.experts[i].type[kGate]),
                      hy4q::type_name(m.experts[i].type[kUp]), hy4q::type_name(m.experts[i].type[kDown]));
        out += b;
        i = j + 1;
    }
    return out;
}

}  // namespace strata::hy4_flash
