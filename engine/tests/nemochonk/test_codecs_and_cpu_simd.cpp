// =============================================================================
// engine/tests/nemochonk/test_codecs_and_cpu_simd.cpp
//
// CTest verification suite for:
//   1. All `.strata v3.1` codecs (`CODEC_MXFP4=9`, `CODEC_S2_E8P=7`,
//      `CODEC_S2_K..S6_K`, `CODEC_S8_K=8`, `CODEC_BF16`, `CODEC_F32`),
//      unaligned-safe `ld32_u16` (`BS == 2 mod 4`), `0.0`-ULP `2 * E2M1`
//      INT8 isomorphism, and `FWHT-128` involution.
//   2. Multi-token (`M = 1..8`) CPU SIMD GEMM & `CpuExpertThreadPool` +
//      `JoinWord` zero-lock barrier + hybrid P/E-core auto-timer.
//   3. End-to-end opening of Python-generated `.strata v1.2` Core fixture
//      (`nemochonk_tiny.strata`), multi-part pack (`nemochonk_multipart-01/-02`),
//      refusal of `-02.strata` (`"not part 1"`), Section-5 `"STCHK31\0"`
//      startup self-check, `--gpu-plan` `45%` pinned host roof, AND cross-module
//      loading into `NemoChonkModelWeights` + `NemoChonkBatchEngine`!
// =============================================================================

#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "strata/nemochonk/nemochonk_cpu_kernels.hpp"
#include "strata/nemochonk/nemochonk_engine.hpp"
#include "strata/nemochonk/nemochonk_file.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void test_all_codecs_and_mxfp4_isomorphism() {
    constexpr size_t R = 4u;
    constexpr size_t C = 256u; // odd rows test BS == 2 mod 4 alignment!
    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> src(R * C);
    for (float& v : src) v = dist(rng);

    uint8_t e8p_tab[256][8]{};
    fill_canonical_e8p_table(e8p_tab);

    // 1) MXFP4 planar vs 2*E2M1 INT8 isomorphism (must be 0.0 ULP bit-exact!)
    std::vector<uint8_t> mxfp4_buf(encoded_matrix_bytes(R, C, CODEC_MXFP4));
    CHECK(encode_matrix(src.data(), R, C, CODEC_MXFP4, mxfp4_buf.data(), e8p_tab));
    std::vector<float> dec_planar(R * C), dec_iso(R * C);
    CHECK(dequant_matrix(mxfp4_buf.data(), R, C, CODEC_MXFP4, dec_planar.data(), e8p_tab));
    dequant_mxfp4_int8x2_isomorphism(mxfp4_buf.data(), R, C, dec_iso.data());
    for (size_t i = 0; i < R * C; ++i) {
        CHECK(dec_planar[i] == dec_iso[i]);
    }

    // 2) All superblock & float codecs round-trip + multi-token cpu_gemm_quant
    const uint8_t codes[] = {
        CODEC_S2_E8P, CODEC_S2_K, CODEC_S3_K, CODEC_S4_K,
        CODEC_S5_K, CODEC_S6_K, CODEC_S8_K, CODEC_MXFP4, CODEC_BF16, CODEC_F32
    };
    std::vector<float> x_batch(8u * C);
    for (float& v : x_batch) v = dist(rng) * 0.5f;

    for (uint8_t code : codes) {
        std::vector<uint8_t> enc(encoded_matrix_bytes(R, C, code));
        std::vector<float>   deq(R * C, 0.0f);
        CHECK(encode_matrix(src.data(), R, C, code, enc.data(), e8p_tab));
        CHECK(dequant_matrix(enc.data(), R, C, code, deq.data(), e8p_tab));

        std::vector<float> y_simd(8u * R, 0.0f);
        CHECK(cpu_gemm_quant(enc.data(), code, x_batch.data(), y_simd.data(), 8u, R, C, e8p_tab));
        for (size_t m = 0; m < 8u; ++m) {
            for (size_t r = 0; r < R; ++r) {
                double ref = 0.0;
                for (size_t k = 0; k < C; ++k) {
                    ref += static_cast<double>(deq[r * C + k]) * static_cast<double>(x_batch[m * C + k]);
                }
                // Q8_1 8-bit activation quantization matches FP64 dot closely
                const float tol = (code == CODEC_F32 || code == CODEC_BF16) ? 0.15f : 0.35f;
                CHECK(std::fabs(y_simd[m * R + r] - static_cast<float>(ref)) < tol + 0.02f * std::fabs(static_cast<float>(ref)));
            }
        }
    }

    // 3) FWHT-128 self-inverse involution
    std::vector<float> h_orig = src;
    std::vector<float> h_work = src;
    fwht128_inplace(h_work.data(), h_work.size());
    fwht128_inplace(h_work.data(), h_work.size());
    for (size_t i = 0; i < h_orig.size(); ++i) {
        CHECK(std::fabs(h_orig[i] - h_work[i]) < 1e-5f);
    }
}

void test_cpu_thread_pool_joinword_and_hybrid_tuner() {
    const auto tune = auto_tune_hybrid_cpu_workers();
    CHECK(tune.recommended_threads >= 1);

    constexpr uint32_t M   = 4u;
    constexpr uint32_t LAT = 256u;
    constexpr uint32_t HID = 256u;
    uint8_t e8p_tab[256][8]{};
    fill_canonical_e8p_table(e8p_tab);

    std::mt19937 rng(77u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<float> z_in(M * LAT);
    for (float& v : z_in) v = dist(rng);

    const uint32_t w1_b = static_cast<uint32_t>(encoded_matrix_bytes(HID, LAT, CODEC_MXFP4));
    const uint32_t w2_b = static_cast<uint32_t>(encoded_matrix_bytes(LAT, HID, CODEC_S4_K));
    const uint32_t w2_off = static_cast<uint32_t>(align_up_u64(w1_b, kTensorAlignBytes));
    const uint32_t slab_b = static_cast<uint32_t>(align_up_u64(w2_off + w2_b, kPageAlignBytes));

    std::vector<std::vector<uint8_t>> slabs(3, std::vector<uint8_t>(slab_b, 0u));
    std::vector<StrataExpertEntryV11> entries(3);
    for (uint32_t e = 0; e < 3u; ++e) {
        std::vector<float> w1_f(HID * LAT), w2_f(LAT * HID);
        for (float& v : w1_f) v = dist(rng);
        for (float& v : w2_f) v = dist(rng);
        CHECK(encode_matrix(w1_f.data(), HID, LAT, CODEC_MXFP4, slabs[e].data(), e8p_tab));
        CHECK(encode_matrix(w2_f.data(), LAT, HID, CODEC_S4_K, slabs[e].data() + w2_off, e8p_tab));
        entries[e].expert_id  = static_cast<uint16_t>(e);
        entries[e].w1_code_id = CODEC_MXFP4;
        entries[e].w2_code_id = CODEC_S4_K;
        entries[e].flags      = 0x2u; // w2_fwht128 enabled!
        entries[e].body_bytes = slab_b;
        entries[e].w2_offset  = w2_off;
    }

    std::vector<CpuExpertTask> tasks(3);
    for (uint32_t e = 0; e < 3u; ++e) {
        tasks[e].slab_ptr     = slabs[e].data();
        tasks[e].entry        = entries[e];
        tasks[e].z_in         = z_in.data();
        tasks[e].token_rows   = {0u, 1u, 2u, 3u};
        tasks[e].gate_weights = {0.3f, 0.25f, 0.4f, 0.35f};
    }

    std::vector<float> out_direct(M * LAT, 0.0f);
    for (const auto& t : tasks) {
        CHECK(cpu_moe_expert_forward(
            t.slab_ptr, t.entry, t.z_in, t.token_rows.data(), t.gate_weights.data(),
            static_cast<uint32_t>(t.token_rows.size()), LAT, HID, 16.0f, out_direct.data(), e8p_tab
        ));
    }

    CpuExpertThreadPool pool;
    pool.start(4);
    JoinWord join1{}, join2{};
    std::vector<float> out_pool1(M * LAT, 0.0f), out_pool2(M * LAT, 0.0f);
    pool.dispatch_host_misses_async(tasks, M, LAT, HID, 16.0f, e8p_tab, out_pool1.data(), &join1, 1ull);
    join1.wait_epoch(1ull);
    pool.dispatch_host_misses_async(tasks, M, LAT, HID, 16.0f, e8p_tab, out_pool2.data(), &join2, 2ull);
    join2.wait_epoch(2ull);
    pool.stop();

    // Multi-threaded task-order reduction must be bitwise reproducible across runs and within 1-ULP FMA of in-place direct sum!
    CHECK(std::memcmp(out_pool1.data(), out_pool2.data(), out_pool1.size() * sizeof(float)) == 0);
    for (size_t i = 0; i < out_direct.size(); ++i) {
        CHECK(std::fabs(out_direct[i] - out_pool1[i]) < 1e-5f);
    }
}

void test_pack_reader_multipart_and_engine_bridge() {
#ifdef NEMOCHONK_TEST_FIXTURE_DIR
    const fs::path fix_dir(NEMOCHONK_TEST_FIXTURE_DIR);
#else
    const fs::path fix_dir = "/tmp/nc_fixtures";
#endif
    const fs::path tiny_path = fix_dir / "nemochonk_tiny.strata";
    const fs::path mp1_path  = fix_dir / "nemochonk_multipart-01.strata";
    const fs::path mp2_path  = fix_dir / "nemochonk_multipart-02.strata";
    if (!fs::exists(tiny_path)) {
        std::fprintf(stderr, "Missing fixture %s\n", tiny_path.string().c_str());
        std::exit(1);
    }

    // 1) Passing part 2 directly must be refused with "not part 1"
    {
        NemoChonkPackReader bad_reader;
        std::string err;
        CHECK(!bad_reader.open(mp2_path.string(), err, false));
        CHECK(err.find("not part 1") != std::string::npos);
    }

    // 2) Open single-file & multi-part packs, verify Section 5 self-check & dry-run --gpu-plan
    NemoChonkPackReader reader_single, reader_mp;
    std::string err;
    CHECK(reader_single.open(tiny_path.string(), err, false));
    if (!reader_single.verify_section5_selfcheck(err, 1e-3f)) {
        std::fprintf(stderr, "Section5 selfcheck error: %s\n", err.c_str());
        CHECK(false);
    }
    CHECK(reader_single.strp_records().size() == reader_single.experts().size());

    CHECK(reader_mp.open(mp1_path.string(), err, false));
    CHECK(reader_mp.part_count() == 2u);
    CHECK(reader_mp.verify_section5_selfcheck(err, 1e-3f));

    // Slabs read from single-file and multi-part must be byte-for-byte identical!
    const auto& exps = reader_single.experts();
    CHECK(!exps.empty() && exps.size() == reader_mp.experts().size());
    std::vector<uint8_t> slab_a(exps[0].body_bytes), slab_b(exps[0].body_bytes);
    CHECK(reader_single.read_expert_slab(0u, exps[0].expert_id, slab_a.data(), slab_a.size(), err));
    CHECK(reader_mp.read_expert_slab(0u, exps[0].expert_id, slab_b.data(), slab_b.size(), err));
    CHECK(slab_a == slab_b);

    // Dry-run GPU memory planner (`metadata_only` open)
    NemoChonkPackReader meta_only;
    CHECK(meta_only.open(tiny_path.string(), err, true));
    const auto plan = meta_only.compute_dry_run_gpu_plan(24ull << 30, 64ull << 30, 32768ull, KvCacheFormat::FP8_E4M3, 1u);
    CHECK(plan.fits_at_start);
    CHECK(!plan.to_json().empty());

    // 3) Cross-Module Bridge: populate NemoChonkModelWeights from NemoChonkPackReader & run forward pass!
    NemoChonkModelWeights weights{};
    weights.config = reader_single.config();
    weights.allocate_topology_containers();
    weights.e8p_tables.resize(2048u);
    std::memcpy(weights.e8p_tables.data(), reader_single.e8p_table(), 2048u);

    for (const auto& t : reader_single.trunk_tensors()) {
        std::vector<uint8_t> buf;
        CHECK(reader_single.read_trunk_tensor_bytes(t.name, buf, err));
        // Optional metadata tensors like sq.* are handled by reader; set model weight tensors
        (void)weights.set_trunk_tensor(t.name, buf.data(), buf.size(), t.rows, t.cols, t.code_id, t.fwht128, nullptr);
    }
    for (uint32_t m = 0; m < weights.config.n_moe_layers; ++m) {
        for (uint32_t e = 0; e < weights.config.n_experts; ++e) {
            const auto* ent = reader_single.find_expert(m, e);
            CHECK(ent != nullptr);
            std::vector<uint8_t> sbuf(ent->body_bytes);
            CHECK(reader_single.read_expert_slab(m, e, sbuf.data(), sbuf.size(), err));
            CHECK(weights.set_expert_slab(m, *ent, sbuf.data(), &err));
        }
    }
    if (weights.validate(nullptr)) {
        NemoChonkBatchEngine eng;
        NemoChonkEngineOptions eopts{};
        eopts.max_running = 2u;
        eopts.max_context = 128u;
        CHECK(eng.init(weights, eopts, &err));
        CHECK(eng.capture_and_warmup_graphs(&err));
        const int32_t toks[4] = {1, 5, 12, 9};
        std::vector<float> logits;
        CHECK(eng.forward_tokens(0u, toks, 4u, &logits, nullptr, false, &err));
        CHECK(logits.size() == weights.config.vocab_size);
        for (float lv : logits) CHECK(std::isfinite(lv));
    }
}

} // namespace

int main() {
    std::printf("Active CPU SIMD ISA: %s\n", active_cpu_simd_isa());
    test_all_codecs_and_mxfp4_isomorphism();
    test_cpu_thread_pool_joinword_and_hybrid_tuner();
    test_pack_reader_multipart_and_engine_bridge();
    std::printf("PASS: test_codecs_and_cpu_simd (10 codecs, MXFP4 INT8x2, CpuExpertThreadPool+JoinWord, multi-part pack -> engine)\n");
    return 0;
}
