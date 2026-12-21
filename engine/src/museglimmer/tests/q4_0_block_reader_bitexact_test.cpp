// engine/src/museglimmer/tests/q4_0_block_reader_bitexact_test.cpp - CPU-only audit: is the museglimmer
// deq32<T_Q4_0> block reader (muse_impl.cuh) bit-exact against the shared reference
// strata::quant::dequant_row (src/quant/dequant.cpp, ggml's dequantize_row_q4_0) and against the
// GGUF/ggml block_q4_0 spec, on REAL tensors from a GGUF (default: /mnt/data2/AI/Models/dflash-official-Q4_0.gguf)?
//
// WHY: the DFlash-2 drafter's Q4_0 weights never get a single accepted proposal (0/284, 0/852) while
// Q8_0 weights of the same code get 36%.  If the block reader permutes a row's 32 values within each
// 18-byte block, every drafter projection computes the wrong dot product and every proposal is junk.
//
// The ggml block_q4_0 layout (the one llama.cpp's quantizer WRITES, so the one a GGUF holds):
//   18 bytes = fp16 scale d + 16 bytes of nibbles; element j of the block is
//   y[j]      = d * (low  nibble of qs[j] - 8)   for j = 0..15
//   y[j + 16] = d * (high nibble of qs[j] - 8)
// ("half-block": the block's first half lives in the low nibbles of qs[0..15], the second half in the
// high nibbles).  Evidence in-tree: strata::quant::dequant.cpp dequant_q4_0 ("y[i*qk + j + 0] = x0*d;
// y[i*qk + j + qk/2] = x1*d", derived from ggml at 3cf03257f), include/strata/kernels/kv_q4.hpp
// block_q4_0 ("element j in the low nibble of qs[j], j + 16 in the high one"), and
// include/strata/quant/strata-quant-common.h block_q4_0.
//
// This test runs NO GPU code.  deq32 is __device__-only, so each reader is mirrored here verbatim on
// the host.  Two readers are compared:
//   * OLD - the deq32<T_Q4_0> expression added in commit d86957ba2 (the accepted=0 build): even/odd
//     nibble interleave + unfused bias `d*q - 8.0f*d`.  Expected to FAIL; that failure is the root cause.
//   * CURRENT - the expression now in muse_impl.cuh (ggml half-block order + `d * (q - 8)`).  The PIN
//     below requires the exact arithmetic lines to be present in muse_impl.cuh, so the CURRENT mirror
//     cannot silently diverge from the source; if the pin fails, REVALIDATE the mirror before trusting
//     any result.  Expected to be bit-exact; this file is the regression gate.
//
// Comparisons, per 32-element block of every Q4_0 element of every tensor (full sweep):
//   A  old        : OLD reader     vs dequant_row  (informational; expected FAIL = root cause)
//   B  current    : CURRENT reader vs dequant_row  (the gate; must be 100% bit-exact)
//   C  unfused    : ggml order + old bias `d*q - 8.0f*d` vs dequant_row (isolates the bias ULPs)
//   D  spec       : independent decoder written from the spec text vs dequant_row (ref conformance)
//   plus: nibble-order map as integers (permutation proof: ours[l] == ref[(l/2)+16*(l&1)]),
//   fp16 scale decode (h2f mirror vs strata::quant::fp16_to_fp32, bit-equal), row stride / padding /
//   offset-overlap geometry checks, and a synthetic Q8_0 control that must PASS (harness soundness).
//
// Build (CPU only):
//   g++ -O2 -std=c++17 -ffp-contract=off -I <repo>/engine/include \
//       <repo>/engine/src/museglimmer/tests/q4_0_block_reader_bitexact_test.cpp \
//       <repo>/engine/src/quant/dequant.cpp \
//       -o q4_0_block_reader_bitexact_test
// Run:
//   ./q4_0_block_reader_bitexact_test [model.gguf] [muse_impl.cuh]
// Exit code: 0 iff the CURRENT reader is bit-exact on every audited value and all controls pass.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"

namespace {

// ---- helpers ----------------------------------------------------------------------------------------------------

uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

float bitsf(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

uint16_t ld16_host(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

// Mirror of muse_impl.cuh's device h2f (same algorithm: exact for every fp16 bit pattern).
float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = std::ldexp((float) m, -24);
        return s ? -v : v;
    }
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    return bitsf(f);
}

// ---- the readers -----------------------------------------------------------------------------------------------

// OLD: verbatim transcription of the deq32<T_Q4_0> expression added in d86957ba2 (accepted=0 build).
void old_q4_0(const uint8_t* row, int c, float* out) {
    const uint8_t* b = row + 18 * c;   // d + 32 nibbles
    const float d = h2f_host(ld16_host(b));
    for (int l = 0; l < 32; ++l) out[l] = d * (float) ((b[2 + l / 2] >> (4 * (l & 1))) & 0xF) - 8.0f * d;
}

// CURRENT: verbatim transcription of the arithmetic lines now in muse_impl.cuh (PIN below).
void current_q4_0(const uint8_t* row, int c, float* out) {
    const uint8_t* b = row + 18 * c;
    const float d = h2f_host(ld16_host(b));
    for (int l = 0; l < 16; ++l) {
        out[l] = (float) ((b[2 + l] & 0x0F) - 8) * d;
        out[l + 16] = (float) ((b[2 + l] >> 4) - 8) * d;
    }
}

// ggml element order with the OLD bias form (isolate the subtract-8 arithmetic from the order bug).
// Note: with FMA contraction allowed the GPU/compiler may round this differently again; this build
// uses -ffp-contract=off so the comparison is pure IEEE double-rounding.
void unfused_fix_q4_0(const uint8_t* row, int c, float* out) {
    const uint8_t* b = row + 18 * c;
    const float d = h2f_host(ld16_host(b));
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (float) (b[2 + j] & 0xF) - 8.0f * d;
        out[j + 16] = d * (float) (b[2 + j] >> 4) - 8.0f * d;
    }
}

// Independent decoder written from the GGUF/ggml spec text (not from dequant.cpp).
void spec_q4_0(const uint8_t* b, float* out) {
    const float d = h2f_host(ld16_host(b));
    for (int j = 0; j < 16; ++j) {
        const int x0 = (b[2 + j] & 0x0F) - 8;
        const int x1 = (b[2 + j] >> 4) - 8;
        out[j] = (float) x0 * d;
        out[j + 16] = (float) x1 * d;
    }
}

// Nibble index (0..15) each reader assigns to block element l.
int old_nibble_at(const uint8_t* b, int l) { return (b[2 + l / 2] >> (4 * (l & 1))) & 0xF; }
int ref_nibble_at(const uint8_t* b, int l) { return (l < 16) ? (b[2 + l] & 0xF) : (b[2 + l - 16] >> 4); }

// Q8_0 control mirror (muse_impl.cuh deq32<T_Q8_0>: d * int8, sequential).
void ours_q8_0(const uint8_t* row, int c, float* out) {
    const uint8_t* b = row + 34 * c;
    const float d = h2f_host(ld16_host(b));
    const int8_t* q = (const int8_t*) (b + 2);
    for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
}

// ---- stats ------------------------------------------------------------------------------------------------------

struct Mode {
    const char* name;
    uint64_t elements = 0, el_exact = 0;
    uint64_t rows = 0, rows_exact = 0;
    uint64_t ulp_sum = 0, ulp_max = 0;
    bool have_first = false;
    std::string first_tensor;
    uint64_t first_row = 0, first_el = 0;
    float first_ours = 0, first_ref = 0;

    void add_row(bool row_ok) {
        ++rows;
        if (row_ok) ++rows_exact;
    }
    void add_el(bool ok, float ours, float ref, const std::string& tensor, uint64_t row, uint64_t el) {
        ++elements;
        if (ok) {
            ++el_exact;
            return;
        }
        if (!have_first) {
            have_first = true;
            first_tensor = tensor;
            first_row = row;
            first_el = el;
            first_ours = ours;
            first_ref = ref;
        }
    }
    void add_ulp(uint32_t ulp) {
        ulp_sum += ulp;
        if (ulp > ulp_max) ulp_max = ulp;
    }
};

uint32_t ulp_distance(float a, float b) {
    const uint32_t ua = fbits(a), ub = fbits(b);
    const int32_t ia = (int32_t) (ua & 0x7fffffffu), ib = (int32_t) (ub & 0x7fffffffu);
    return (uint32_t) (ia > ib ? ia - ib : ib - ia);
}

struct TensorGroup {
    std::string name;
    uint64_t tensors = 0, rows = 0, elements = 0;
    uint64_t old_el_diff = 0, cur_el_diff = 0;
};

std::string group_of(const std::string& tensor) {
    if (tensor.rfind("blk.", 0) == 0) return "blk.* layer weights";
    if (tensor == "fc.weight") return "fc.weight (fuse-lane source)";
    if (tensor.rfind("selector", 0) == 0) return "selector_* (codebook / projections)";
    return "other";
}

}  // namespace

int main(int argc, char** argv) {
    const char* gguf_path = argc > 1 ? argv[1] : "/mnt/data2/AI/Models/dflash-official-Q4_0.gguf";

    // Locate muse_impl.cuh: argv[2], else ../muse_impl.cuh relative to this source file, else guesses.
    std::string impl_path = argc > 2 ? argv[2] : "";
    if (impl_path.empty()) {
        std::string self = __FILE__;
        size_t slash = self.find_last_of("/\\");
        std::string base = slash == std::string::npos ? std::string(".") : self.substr(0, slash);
        for (const std::string& cand : {base + "/../muse_impl.cuh", base + "/muse_impl.cuh",
                                        std::string("engine/src/museglimmer/muse_impl.cuh"),
                                        std::string("/mnt/data2/strata-pr1-engine/engine/src/museglimmer/muse_impl.cuh")}) {
            std::ifstream f(cand);
            if (f.good()) {
                impl_path = cand;
                break;
            }
        }
    }

    int failures = 0;

    // ---- source pin: the CURRENT mirror's arithmetic lines must exist verbatim in muse_impl.cuh -----------------
    {
        std::ifstream f(impl_path);
        if (!f.good()) {
            std::printf("FAIL pin: cannot open muse_impl.cuh (tried '%s'); pass its path as argv[2]\n",
                        impl_path.c_str());
            return 1;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        const char* line0 = "out[l] = (float) ((b[2 + l] & 0x0F) - 8) * d;";
        const char* line1 = "out[l + 16] = (float) ((b[2 + l] >> 4) - 8) * d;";
        if (src.find(line0) == std::string::npos || src.find(line1) == std::string::npos) {
            std::printf("FAIL pin: muse_impl.cuh does not contain the CURRENT T_Q4_0 arithmetic lines:\n");
            std::printf("      %s\n      %s\n", line0, line1);
            std::printf("      The source changed: REVALIDATE current_q4_0() in this test against the new\n");
            std::printf("      expression before trusting any result below (then update the pin).\n");
            return 1;
        }
        std::printf("[ OK ] source pin: muse_impl.cuh contains the CURRENT T_Q4_0 arithmetic lines (%s)\n",
                    impl_path.c_str());
    }

    // ---- harness control: synthetic Q8_0 (a type known to work end-to-end) ---------------------------------------
    {
        uint8_t row[34 * 2];
        for (int i = 0; i < 34 * 2; ++i) row[i] = (uint8_t) (i * 37 + 11);
        const uint16_t s0 = 0x3800, s1 = 0x2C00;   // 0.5, 0.125
        std::memcpy(row + 0, &s0, 2);
        std::memcpy(row + 34, &s1, 2);
        float want[64], got[64];
        if (!strata::quant::dequant_row(strata::quant::Type::Q8_0, row, want, 64)) {
            std::printf("FAIL control: dequant_row does not handle Q8_0\n");
            return 1;
        }
        ours_q8_0(row, 0, got);
        ours_q8_0(row, 1, got + 32);
        if (std::memcmp(want, got, sizeof want) != 0) {
            std::printf("FAIL control: synthetic Q8_0 mirror != dequant_row (harness wiring is broken)\n");
            for (int i = 0; i < 64; ++i)
                if (fbits(want[i]) != fbits(got[i]))
                    std::printf("      el %d: ours %.9g (%08x) ref %.9g (%08x)\n", i, got[i], fbits(got[i]),
                                want[i], fbits(want[i]));
            return 1;
        }
        std::printf("[ OK ] control: synthetic Q8_0 mirror is bit-exact vs dequant_row (64/64 values)\n");
    }

    // ---- synthetic permutation proof ---------------------------------------------------------------------------
    {
        uint8_t block[18] = {0};
        block[0] = 0x00;   // d = 1.0 fp16
        block[1] = 0x3C;
        for (int j = 0; j < 16; ++j) block[2 + j] = (uint8_t) (((j ^ 5) << 4) | j);   // low=j, high=j^5
        float oldv[32], cur[32];
        old_q4_0(block, 0, oldv);
        current_q4_0(block, 0, cur);
        std::printf("     permutation the OLD reader applies (element l of old -> ggml element p):\n       ");
        int fixed_points = 0, perm_ok = 0;
        for (int l = 0; l < 32; ++l) {
            const int p = (l / 2) + 16 * (l & 1);   // old[l] holds ggml element p's value
            const bool ok = old_nibble_at(block, l) == ref_nibble_at(block, p);
            if (ok) ++perm_ok;
            if (p == l) ++fixed_points;
            std::printf("%c%d->%d%s", l ? ',' : ' ', l, p, ok ? "" : "!");
        }
        std::printf("\n       permutation property holds %d/32; fixed points %d/32 (expect 32 and 2: els 0 and 31)\n",
                    perm_ok, fixed_points);
        float specv[32];
        int cur_ok = 0;
        spec_q4_0(block, specv);
        for (int l = 0; l < 32; ++l)
            if (fbits(cur[l]) == fbits(specv[l])) ++cur_ok;
        std::printf("       CURRENT reader on the same block: %d/32 values bit-equal to the spec decoder\n", cur_ok);
        if (perm_ok != 32 || fixed_points != 2 || cur_ok != 32) ++failures;
    }

    // ---- open the GGUF -----------------------------------------------------------------------------------------
    strata::GgufFile file(gguf_path);
    std::printf("\n=== inventory: %s ===\n", gguf_path);
    std::printf("GGUF v%u, %zu tensors, %zu metadata keys, data at %llu, file %llu bytes\n", file.version(),
                file.tensors().size(), file.metadata().size(), (unsigned long long) file.data_start(),
                (unsigned long long) file.file_size());
    if (const auto* arch = file.get("general.architecture"))
        std::printf("general.architecture = %s\n", arch->s.c_str());
    for (const char* key : {"dflash.block_count", "dflash.block_size", "dflash.attention.head_count",
                            "dflash.attention.head_count_kv", "dflash.attention.sliding_window",
                            "dflash.selector_rank", "dflash.selector_top_k", "dflash.conv_kernel_size",
                            "dflash.conv_group_size", "dflash.rope.freq_base"}) {
        if (const auto* v = file.get(key)) {
            std::printf("%s = ", key);
            if (v->is_num()) std::printf("%g\n", v->num());
            else if (v->type == strata::MetaType::STRING) std::printf("\"%s\"\n", v->s.c_str());
            else std::printf("(type %d)\n", (int) v->type);
        }
    }
    if (const auto* v = file.get("dflash.target_layers")) {
        std::printf("dflash.target_layers = [");
        for (size_t i = 0; i < v->items.size(); ++i) std::printf("%s%g", i ? ", " : "", v->items[i].num());
        std::printf("]%s\n", v->count > v->items.size() ? " (truncated)" : "");
    }

    // ---- tensor table + geometry checks -------------------------------------------------------------------------
    struct RowGeom {
        const strata::TensorInfo* ti;
        uint64_t cols, rows, stride, payload;
    };
    std::vector<RowGeom> q4_tensors;
    std::vector<std::pair<uint64_t, uint64_t>> spans;

    std::printf("\n%-34s %-22s %-7s %8s %8s %10s %10s  %s\n", "tensor", "shape (gguf order)", "type", "cols",
                "rows", "row_bytes", "payload", "group");
    for (const auto& t : file.tensors()) {
        const uint64_t cols = t.shape[0];
        uint64_t rows = 1;
        for (size_t d = 1; d < t.shape.size(); ++d) rows *= t.shape[d];
        int be = 0, bb = 0;
        const bool known = strata::block_geometry(t.type, be, bb);
        const uint64_t stride = known && cols % (uint64_t) be == 0 ? (cols / (uint64_t) be) * (uint64_t) bb : 0;
        const uint64_t payload = strata::tensor_payload_bytes(t);
        std::ostringstream sh;
        for (size_t d = 0; d < t.shape.size(); ++d) sh << (d ? "x" : "") << t.shape[d];
        std::printf("%-34s %-22s %-7s %8llu %8llu %10llu %10llu  %s\n", t.name.c_str(), sh.str().c_str(),
                    t.type_name(), (unsigned long long) cols, (unsigned long long) rows,
                    (unsigned long long) stride, (unsigned long long) payload, group_of(t.name).c_str());

        if (payload == 0) {
            std::printf("  FAIL geometry: %s has no known payload size (shape[0]=%llu not a whole block?)\n",
                        t.name.c_str(), (unsigned long long) cols);
            ++failures;
        } else {
            spans.push_back({file.data_start() + t.offset, file.data_start() + t.offset + payload});
            if (t.type == 2) q4_tensors.push_back({&t, cols, rows, stride, payload});
            if (t.type == 2 && cols % 32 != 0) {
                std::printf("  FAIL geometry: %s cols %llu not a multiple of 32\n", t.name.c_str(),
                            (unsigned long long) cols);
                ++failures;
            }
            // tightly packed rows: payload == rows * stride, and muse_dflash's load()/fc-slicing stride
            // (row_bytes_of(type, shape[0])) must equal the file's row size, else every row after the
            // first is read from the wrong offset.
            if (stride && payload != rows * stride) {
                std::printf("  FAIL geometry: %s payload %llu != rows*stride %llu (row padding in the file?)\n",
                            t.name.c_str(), (unsigned long long) payload, (unsigned long long) (rows * stride));
                ++failures;
            }
        }
    }

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) {
            std::printf("FAIL geometry: tensor data spans overlap at file offset %llu\n",
                        (unsigned long long) spans[i].first);
            ++failures;
        }
    std::printf("geometry: %zu tensor spans, no overlap; rows tightly packed (payload == rows * (cols/block)*block_bytes)\n",
                spans.size());
    std::printf("  (muse_dflash load()/fc slicing stride = row_bytes_of(type, cols) == file row size)\n");

    for (const char* name : {"fc.weight", "selector_hidden.weight", "selector_predecessor.weight",
                             "selector_successor.weight"}) {
        const auto* t = file.find(name);
        if (t) {
            const uint64_t rows = t->shape.size() > 1 ? t->shape[1] : 1;
            std::printf("  callout %-30s type=%-5s shape=[%llu,%llu] rows=%llu stride=%llu\n", name,
                        t->type_name(), (unsigned long long) t->shape[0], (unsigned long long) rows,
                        (unsigned long long) rows, (unsigned long long) ((t->shape[0] / 32) * 18));
        } else {
            std::printf("  callout %-30s MISSING\n", name);
        }
    }

    if (q4_tensors.empty()) {
        std::printf("\nno Q4_0 tensors found; nothing to audit\n");
        return failures ? 1 : 0;
    }

    // ---- the audit ----------------------------------------------------------------------------------------------
    std::printf("\n=== bit-exactness vs strata::quant::dequant_row (full sweep of every Q4_0 element) ===\n");

    Mode m_old{"old (d86957ba2)"}, m_cur{"current (working tree)"}, m_unfused{"unfused bias (order fixed)"},
        m_spec{"spec decoder vs ref"};
    uint64_t scales_checked = 0, scales_bad = 0;
    uint64_t nibble_pos_checked = 0, nibble_pos_match = 0;   // OLD reader's positions vs ref's
    uint64_t perm_prop_checked = 0, perm_prop_bad = 0;
    std::map<std::string, TensorGroup> groups;

    for (const auto& tg : q4_tensors) {
        const strata::TensorInfo& t = *tg.ti;
        TensorGroup& g = groups[group_of(t.name)];
        ++g.tensors;
        g.rows += tg.rows;
        g.elements += tg.rows * tg.cols;

        std::vector<uint8_t> row1(tg.stride), row2(tg.stride);
        std::vector<float> ref(tg.cols), oldv(tg.cols), cur(tg.cols), unf(tg.cols), spec(tg.cols);
        uint64_t t_old_el = 0, t_cur_el = 0, t_rows_cur_exact = 0, t_unf_el = 0, t_spec_bad = 0, t_io_bad = 0;

        for (uint64_t r = 0; r < tg.rows; ++r) {
            const uint64_t off = file.data_start() + t.offset + r * tg.stride;
            // page-cache guard: two independent pread passes must agree with each other and with the
            // mmap view (dell-u2 buffered reads can return non-deterministic wrong bytes under load).
            if (!file.pread_at(off, row1.data(), tg.stride) || !file.pread_at(off, row2.data(), tg.stride) ||
                std::memcmp(row1.data(), row2.data(), (size_t) tg.stride) != 0 ||
                std::memcmp(row1.data(), file.tensor_data(t) + r * tg.stride, (size_t) tg.stride) != 0) {
                ++t_io_bad;
                continue;
            }

            if (!strata::quant::dequant_row(strata::quant::Type::Q4_0, row1.data(), ref.data(),
                                            (int64_t) tg.cols)) {
                std::printf("FAIL %s: dequant_row refused Q4_0\n", t.name.c_str());
                ++failures;
                break;
            }

            const int nchunks = (int) (tg.cols / 32);
            bool row_old_ok = true, row_cur_ok = true, row_unf_ok = true, row_spec_ok = true;
            for (int c = 0; c < nchunks; ++c) {
                old_q4_0(row1.data(), c, oldv.data() + 32 * c);
                current_q4_0(row1.data(), c, cur.data() + 32 * c);
                unfused_fix_q4_0(row1.data(), c, unf.data() + 32 * c);
                spec_q4_0(row1.data() + 18 * c, spec.data() + 32 * c);

                const uint8_t* b = row1.data() + 18 * c;
                const uint16_t dh = ld16_host(b);
                ++scales_checked;
                if (fbits(h2f_host(dh)) != fbits(strata::quant::fp16_to_fp32(dh))) ++scales_bad;

                for (int l = 0; l < 32; ++l) {
                    const int el = 32 * c + l;
                    const bool eo = fbits(oldv[el]) == fbits(ref[el]);
                    const bool ec = fbits(cur[el]) == fbits(ref[el]);
                    const bool eu = fbits(unf[el]) == fbits(ref[el]);
                    const bool es = fbits(spec[el]) == fbits(ref[el]);
                    if (!eo) row_old_ok = false;
                    if (!ec) row_cur_ok = false;
                    if (!eu) row_unf_ok = false;
                    if (!es) row_spec_ok = false;
                    m_old.add_el(eo, oldv[el], ref[el], t.name, r, el);
                    m_cur.add_el(ec, cur[el], ref[el], t.name, r, el);
                    m_unfused.add_el(eu, unf[el], ref[el], t.name, r, el);
                    m_spec.add_el(es, spec[el], ref[el], t.name, r, el);
                    if (!eo) ++t_old_el;
                    if (!ec) ++t_cur_el;
                    if (!eu) {
                        ++t_unf_el;
                        m_unfused.add_ulp(ulp_distance(unf[el], ref[el]));
                    }
                    if (!es) ++t_spec_bad;
                    // integer nibble order: OLD vs ref positions, and the permutation property
                    const int on = old_nibble_at(b, l), rn = ref_nibble_at(b, l);
                    ++nibble_pos_checked;
                    if (on == rn) ++nibble_pos_match;
                    const int p = (l / 2) + 16 * (l & 1);
                    ++perm_prop_checked;
                    if (on != ref_nibble_at(b, p)) ++perm_prop_bad;
                }
            }
            m_old.add_row(row_old_ok);
            m_cur.add_row(row_cur_ok);
            m_unfused.add_row(row_unf_ok);
            m_spec.add_row(row_spec_ok);
            if (row_cur_ok) ++t_rows_cur_exact;
        }

        // group totals (element-level, whole tensor)
        g.old_el_diff += t_old_el;
        g.cur_el_diff += t_cur_el;

        std::printf("%-34s rows %8llu  old-differ %10llu el  current-differ %8llu el  unfused-differ %8llu  "
                    "spec-differ %llu  io-unstable %llu  (rows current-exact %llu/%llu)\n",
                    t.name.c_str(), (unsigned long long) tg.rows, (unsigned long long) t_old_el,
                    (unsigned long long) t_cur_el, (unsigned long long) t_unf_el, (unsigned long long) t_spec_bad,
                    (unsigned long long) t_io_bad, (unsigned long long) t_rows_cur_exact, (unsigned long long) tg.rows);
        if (t_cur_el || t_spec_bad) ++failures;
        if (t_io_bad) {
            std::printf("  FAIL io: %llu rows of %s disagreed between repeated reads (page cache instability)\n",
                        (unsigned long long) t_io_bad, t.name.c_str());
            ++failures;
        }
    }

    // ---- verdicts ----------------------------------------------------------------------------------------------
    auto verdict = [&](const char* label, const Mode& m, bool gate) {
        const bool exact = m.el_exact == m.elements;
        std::printf("%-34s %s  %llu/%llu elements bit-exact, %llu/%llu rows exact", label,
                    exact ? "PASS" : (gate ? "FAIL" : "FAIL (expected: root cause)"),
                    (unsigned long long) m.el_exact, (unsigned long long) m.elements,
                    (unsigned long long) m.rows_exact, (unsigned long long) m.rows);
        if (!exact && m.have_first)
            std::printf("  first mismatch: %s row %llu el %llu ours %.9g (%08x) ref %.9g (%08x)",
                        m.first_tensor.c_str(), (unsigned long long) m.first_row, (unsigned long long) m.first_el,
                        m.first_ours, fbits(m.first_ours), m.first_ref, fbits(m.first_ref));
        if (m.ulp_max) std::printf("  ulp max %llu", (unsigned long long) m.ulp_max);
        std::printf("\n");
        return exact;
    };

    std::printf("\n=== verdicts ===\n");
    verdict("OLD reader d86957ba2 vs ref", m_old, false);   // expected FAIL: the root cause
    const bool cur_ok = verdict("CURRENT reader vs ref (gate)", m_cur, true);
    verdict("unfused bias (order fixed)", m_unfused, false);   // informational
    const bool spec_ok = verdict("spec decoder vs ref", m_spec, true);

    if (!cur_ok) ++failures;
    if (!spec_ok) ++failures;

    std::printf("\nnibble order (integers): OLD==ref at %llu/%llu positions (only elements 0 and 31 can match)\n",
                (unsigned long long) nibble_pos_match, (unsigned long long) nibble_pos_checked);
    std::printf("permutation property old[l] == ref[(l/2) + 16*(l&1)]: %llu/%llu hold\n",
                (unsigned long long) (perm_prop_checked - perm_prop_bad), (unsigned long long) perm_prop_checked);
    std::printf("fp16 scales: h2f mirror == strata::quant::fp16_to_fp32 bit-equal on %llu/%llu scales\n",
                (unsigned long long) (scales_checked - scales_bad), (unsigned long long) scales_checked);
    if (scales_bad) ++failures;
    if (perm_prop_bad) ++failures;

    std::printf("\n=== per tensor group ===\n");
    for (const auto& kv : groups) {
        std::printf("%-28s %llu tensors, %llu rows, %llu Q4_0 elements: OLD differs on %llu el, CURRENT differs on %llu el\n",
                    kv.first.c_str(), (unsigned long long) kv.second.tensors, (unsigned long long) kv.second.rows,
                    (unsigned long long) kv.second.elements, (unsigned long long) kv.second.old_el_diff,
                    (unsigned long long) kv.second.cur_el_diff);
    }

    if (m_old.el_exact == m_old.elements)
        std::printf("\nNOTE: the OLD reader matched the reference everywhere - the root-cause premise is wrong.\n");
    else {
        std::printf("\nROOT CAUSE (OLD reader): %.4f%% of elements bit-exact (%llu/%llu); within-block permutation\n",
                    m_old.elements ? 100.0 * (double) m_old.el_exact / (double) m_old.elements : 0.0,
                    (unsigned long long) m_old.el_exact, (unsigned long long) m_old.elements);
        std::printf("        old[l] = ref[(l/2) + 16*(l&1)]: every 32-value block is read as an even/odd interleave\n");
        std::printf("        of the two 16-value halves, so all drafter GEMVs dot permuted weights with activations.\n");
    }
    if (m_unfused.el_exact != m_unfused.elements)
        std::printf("        Secondary: even with order fixed, unfused `d*q - 8.0f*d` differs in ULPs (max %llu)\n"
                    "        from ggml's `d*(q-8)`; the CURRENT fused form is bit-exact.\n",
                    (unsigned long long) m_unfused.ulp_max);

    std::printf("%s\n", failures ? "OVERALL: FAIL (see lines above)" : "OVERALL: PASS");
    return failures ? 1 : 0;
}
