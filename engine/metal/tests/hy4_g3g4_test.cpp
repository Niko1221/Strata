// SPDX-License-Identifier: MIT
// engine/metal/tests/hy4_g3g4_test.cpp - Host unit tests for Hy4.1-Flash Metal G3 (Exact Reply-Token Preservation)
// and G4 (Image-Hash Prefix Reuse).  Pure C++20, no GPU required.
#include "session_g3g4.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace strata::hy4_flash;

static int g_failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    g_failures += !ok;
}

static bool write_synthetic_gguf(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_u32 = [&](uint32_t v) { return wr(&v, 4); };
    auto wr_u64 = [&](uint64_t v) { return wr(&v, 8); };
    auto wr_str = [&](const std::string& s) {
        return wr_u64((uint64_t) s.size()) && (s.empty() || wr(s.data(), s.size()));
    };
    const std::vector<std::string> toks = {
        "<|eos|>",             // 0 (special)
        "\xC4\xA0hello",       // 1 (" hello" in GPT-2 byte BPE: U+0120 = 0xC4 0xA0)
        "\xC4\xA0world",       // 2 (" world")
        "\xC4\xA0hello\xC4\xA0world", // 3 (" hello world" merged)
        "!",                   // 4
        "user:",               // 5
        "ok",                  // 6
    };
    const std::vector<int32_t> types = {3, 1, 1, 1, 1, 1, 1};
    bool ok = wr_u32(0x46554747u) && wr_u32(3u) && wr_u64(0u) && wr_u64(3u);
    // kv 0: tokenizer.ggml.model = "gpt2"
    ok = ok && wr_str("tokenizer.ggml.model") && wr_u32(8u) && wr_str("gpt2");
    // kv 1: tokenizer.ggml.tokens = string[]
    ok = ok && wr_str("tokenizer.ggml.tokens") && wr_u32(9u) && wr_u32(8u) && wr_u64((uint64_t) toks.size());
    for (const auto& t : toks) ok = ok && wr_str(t);
    // kv 2: tokenizer.ggml.token_type = int32[]
    ok = ok && wr_str("tokenizer.ggml.token_type") && wr_u32(9u) && wr_u32(5u) && wr_u64((uint64_t) types.size());
    for (int32_t ty : types) ok = ok && wr_u32((uint32_t) ty);
    std::fclose(f);
    return ok;
}

int main() {
    // 1. G3 VocabTable GGUF loader + GPT-2 byte BPE piece decoding
    {
        const std::string tmp = "/tmp/hy4_g3g4_test_" + std::to_string((long long) ::getpid()) + ".gguf";
        check(write_synthetic_gguf(tmp), "write synthetic GGUF vocab");
        VocabTable vt;
        check(vt.load_from_gguf(tmp), "VocabTable::load_from_gguf loads synthetic GGUF");
        ::unlink(tmp.c_str());
        check(vt.size() == 7, "VocabTable has 7 pieces");
        check(vt.pieces[0] == "<|eos|>" && vt.is_special[0] == 1, "special token preserved verbatim");
        check(vt.pieces[1] == " hello", "GPT-2 U+0120 decodes to leading space");
        check(vt.pieces[3] == " hello world", "GPT-2 multi-space piece decodes verbatim");
    }

    // 2. G3 ReplyTokenLedger: single-turn BPE drift canonicalization, stop-token strip, byte-exact guard
    {
        VocabTable vt;
        vt.set_pieces({"<|eos|>", "hel", "lo", "hello", " world", "!", "user:", "next", "edit"});
        const int32_t V = vt.size();
        const std::vector<int32_t> stops = {0};
        ReplyTokenLedger ledger;

        // Turn 1: prompt [5, 1] -> model emitted [1, 2, 4, 0] ("hello world" + eos)
        const std::vector<int32_t> p1 = {5, 1};
        const std::vector<int32_t> r1 = {1, 2, 4, 0};
        ledger.record(p1, r1.data(), r1.size(), stops, vt);
        check(ledger.size() == 1, "G3 ledger recorded turn 1");

        // Turn 2: client re-tokenized "hello world" as [3, 4] (merged "hello") instead of [1, 2, 4]!
        std::vector<int32_t> seq = {5, 1, 3, 4, 5, 7};
        std::vector<int32_t> key = seq;
        int replaced = 0;
        const int splices = ledger.canonicalize(seq, key, vt, V, &replaced);
        check(splices == 1 && replaced == 2, "G3 canonicalized 1 drifted reply span (2 tokens -> 3)");
        const std::vector<int32_t> want = {5, 1, 1, 2, 4, 5, 7};
        check(seq == want && key == want, "G3 spliced exact original reply tokens [1, 2, 4]");

        // Client edited the reply ("edit world") -> MUST NOT splice!
        std::vector<int32_t> edited = {5, 1, 8, 4, 5, 7};
        std::vector<int32_t> edited_key = edited;
        const int s2 = ledger.canonicalize(edited, edited_key, vt, V, &replaced);
        check(s2 == 0 && edited[2] == 8, "G3 byte-exact guard leaves edited replies untouched");
    }

    // 3. G4 Image hashing + synthetic prefix keys + clamping + uncached image counting
    {
        VisionGeometry vg;
        vg.hidden = 1152;
        vg.out_hidden = 3072;
        vg.patch = 16;
        vg.merge = 2;
        vg.max_pixels = 4194304;
        vg.image_token = 99;
        const int32_t V = 200;

        BundlePicture picA;
        picA.start = 2;
        picA.w = 64;
        picA.h = 64;
        picA.count = image_token_count(vg, picA.h, picA.w);   // (64/32)*(64/32 + 1) = 2 * 3 = 6
        picA.rgb.assign((size_t) picA.w * (size_t) picA.h * 3, 0x42u);

        BundlePicture picA_copy = picA;
        BundlePicture picB = picA;
        picB.rgb[100] = 0x43u;  // 1 pixel byte differs

        BundlePicture picResized;
        picResized.start = 2;
        picResized.w = 96;
        picResized.h = 64;
        picResized.count = image_token_count(vg, picResized.h, picResized.w);
        picResized.rgb.assign((size_t) picResized.w * (size_t) picResized.h * 3, 0x42u);

        const uint64_t hA1 = hash_bundle_picture(picA, vg);
        const uint64_t hA2 = hash_bundle_picture(picA_copy, vg);
        const uint64_t hB = hash_bundle_picture(picB, vg);
        const uint64_t hR = hash_bundle_picture(picResized, vg);
        check(hA1 == hA2, "G4 identical picture hashes deterministically");
        check(hA1 != hB, "G4 single-byte pixel difference changes image hash");
        check(hA1 != hR, "G4 resized picture changes image hash");

        VisionGeometry vg2 = vg;
        vg2.out_hidden = 4096;
        check(hash_bundle_picture(picA, vg2) != hA1, "G4 vision config change changes image hash");

        // Build prompt: [10, 11, <6x image_token>, 12, 13]
        std::vector<int32_t> seq = {10, 11, 99, 99, 99, 99, 99, 99, 12, 13};
        std::vector<ImageSpan> spans;
        std::string err = build_image_spans(spans, seq.data(), (int64_t) seq.size(), vg.image_token,
                                            {{picA.h / vg.patch, picA.w / vg.patch}}, vg.merge);
        check(err.empty() && spans.size() == 1 && spans[0].start == 2 && spans[0].count == 6,
              "G4 build_image_spans locates 6-token span at [2..8)");

        std::vector<int32_t> keysA, keysB;
        check(build_vision_prefix_keys(seq, spans, {hA1}, V, keysA, err), "G4 build_vision_prefix_keys picA");
        check(build_vision_prefix_keys(seq, spans, {hB}, V, keysB, err), "G4 build_vision_prefix_keys picB");
        bool all_above_v = true;
        for (int i = 2; i < 8; ++i) all_above_v = all_above_v && (keysA[(size_t) i] >= V);
        check(all_above_v, "G4 synthetic vision prefix keys are strictly >= vocab_size");
        check(keysA[0] == 10 && keysA[1] == 11 && keysA[8] == 12, "G4 text tokens keep real IDs");
        check(keysA[2] != keysB[2], "G4 different same-size pictures diverge at span start (prefix [0..2) still reusable)");

        // Clamping checks
        check(clamp_prefix_for_images(5, spans, (int) seq.size()) == 2,
              "G4 clamp_prefix_for_images never splits inside image span [2..8)");
        check(clamp_prefix_for_images(8, spans, (int) seq.size()) == 8,
              "G4 clamp_prefix_for_images allows exact reuse past cached image span");
        check(clamp_prefix_for_images(10, spans, (int) seq.size()) == 9,
              "G4 clamp_prefix_for_images keeps >= 1 tail token");
        check(count_uncached_images(spans, 8) == 0, "G4 count_uncached_images == 0 when picture is in reused prefix");
        check(count_uncached_images(spans, 2) == 1, "G4 count_uncached_images == 1 when reuse stops before picture");
    }

    // 4. Combined G3 + G4: multi-turn multimodal BPE drift shifting a second picture's start index
    {
        VocabTable vt;
        vt.set_pieces({"<|eos|>", "a", "b", "ab", "u1", "u2", "<img_pad>"});
        const int32_t V = vt.size();
        VisionGeometry vg;
        vg.hidden = 1152; vg.out_hidden = 3072; vg.patch = 16; vg.merge = 2; vg.max_pixels = 4194304; vg.image_token = 6;

        BundlePicture p1; p1.w = 32; p1.h = 32; p1.count = 2; p1.rgb.assign(32 * 32 * 3, 0x11u);
        BundlePicture p2; p2.w = 32; p2.h = 32; p2.count = 2; p2.rgb.assign(32 * 32 * 3, 0x22u);
        const uint64_t h1 = hash_bundle_picture(p1, vg), h2 = hash_bundle_picture(p2, vg);

        // Turn 1 prompt: [4, 6, 6, 5] -> emitted reply [1, 2] ("ab")
        std::vector<int32_t> t1_seq = {4, 6, 6, 5};
        std::vector<ImageSpan> t1_sp;
        std::string err = build_image_spans(t1_sp, t1_seq.data(), (int64_t) t1_seq.size(), 6, {{2, 2}}, 2);
        std::vector<int32_t> t1_keys;
        check(err.empty() && build_vision_prefix_keys(t1_seq, t1_sp, {h1}, V, t1_keys, err), "G3+G4 turn 1 keys");

        ReplyTokenLedger ledger;
        const std::vector<int32_t> r1 = {1, 2};
        ledger.record(t1_keys, r1.data(), r1.size(), {0}, vt);

        // Turn 2 prompt: same pic1 + drifted reply [3] ("ab") + new pic2 [6, 6] + follow-up [5]
        std::vector<int32_t> t2_seq = {4, 6, 6, 5, 3, 6, 6, 5};
        std::vector<ImageSpan> t2_sp;
        err = build_image_spans(t2_sp, t2_seq.data(), (int64_t) t2_seq.size(), 6, {{2, 2}, {2, 2}}, 2);
        std::vector<int32_t> t2_keys;
        check(err.empty() && build_vision_prefix_keys(t2_seq, t2_sp, {h1, h2}, V, t2_keys, err), "G3+G4 turn 2 pre-splice keys");

        int rep = 0;
        const int sp = ledger.canonicalize(t2_seq, t2_keys, vt, V, &rep);
        check(sp == 1 && rep == 1, "G3+G4 spliced drifted reply after picture 1");
        // Re-locate spans after splice: pic2 shifted from start=5 to start=6!
        err = build_image_spans(t2_sp, t2_seq.data(), (int64_t) t2_seq.size(), 6, {{2, 2}, {2, 2}}, 2);
        check(err.empty() && t2_sp.size() == 2 && t2_sp[0].start == 1 && t2_sp[1].start == 6,
              "G3+G4 post-splice build_image_spans tracks shifted picture 2 at start=6");
        check(build_vision_prefix_keys(t2_seq, t2_sp, {h1, h2}, V, t2_keys, err), "G3+G4 rebuilt post-splice keys");
        // Live cache held t1_keys + [1, 2] (len 6) -> reuse = 6 -> pic1 cached (0 ViT), pic2 uncached (1 ViT)!
        check(count_uncached_images(t2_sp, 6) == 1, "G3+G4 reuses pic1 + exact reply (len 6), encodes only pic2");
    }

    std::printf("%s\n", g_failures ? "FAILED" : "all passed");
    return g_failures ? 1 : 0;
}
