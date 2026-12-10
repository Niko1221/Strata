// src/core/token_mask_test.cpp - CPU unit tests for strata::core::token_mask.hpp.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/token_mask.hpp"

namespace {

std::string b64_encode(const std::vector<uint32_t>& words) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> bytes(words.size() * 4);
    for (size_t i = 0; i < words.size(); ++i) {
        bytes[4 * i + 0] = (uint8_t) (words[i] & 0xFFu);
        bytes[4 * i + 1] = (uint8_t) ((words[i] >> 8) & 0xFFu);
        bytes[4 * i + 2] = (uint8_t) ((words[i] >> 16) & 0xFFu);
        bytes[4 * i + 3] = (uint8_t) ((words[i] >> 24) & 0xFFu);
    }
    std::string out;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        uint32_t v = (uint32_t) bytes[i] << 16;
        if (i + 1 < bytes.size()) v |= (uint32_t) bytes[i + 1] << 8;
        if (i + 2 < bytes.size()) v |= (uint32_t) bytes[i + 2];
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(i + 1 < bytes.size() ? kTab[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < bytes.size() ? kTab[v & 63] : '=');
    }
    return out;
}

}  // namespace

int main() {
    using namespace strata::core;

    // 1. Base64 round-trip and error rejection.
    {
        const std::vector<uint32_t> src = {0x00000005u, 0x80000001u, 0xDEADBEEFu};
        std::vector<uint32_t> dst;
        assert(mask_b64_words(b64_encode(src).c_str(), dst));
        assert(dst == src);
        assert(!mask_b64_words("!!invalid!!", dst));
        assert(!mask_b64_words("AA==", dst));  // 1 byte, not a multiple of 4
    }

    // 2. Parse MF / MF cut / MK / MKN and reject malformed replies.
    {
        bool masked = true;
        int rows = 9;
        std::vector<uint32_t> words;
        std::vector<int32_t> cut;
        std::string err;

        assert(mask_parse_reply_rows("MF", masked, rows, words, cut, err));
        assert(!masked && rows == 0 && words.empty() && cut.empty());

        assert(mask_parse_reply_rows("MF cut=248069,151668", masked, rows, words, cut, err));
        assert(!masked && rows == 0 && cut.size() == 2 && cut[0] == 248069 && cut[1] == 151668);

        const std::string b0 = b64_encode({0x01u, 0x02u});
        const std::string b1 = b64_encode({0x04u, 0x08u});
        assert(mask_parse_reply_rows("MK " + b0, masked, rows, words, cut, err));
        assert(masked && rows == 1 && words.size() == 2 && words[0] == 0x01u && words[1] == 0x02u);

        assert(mask_parse_reply_rows("MKN 2 " + b0 + " " + b1, masked, rows, words, cut, err));
        assert(masked && rows == 2 && words.size() == 4 && words[2] == 0x04u && words[3] == 0x08u);

        assert(!mask_parse_reply_rows("MKN 9 " + b0, masked, rows, words, cut, err));
        assert(!mask_parse_reply_rows("MKN 2 " + b0 + " " + b64_encode({0x01u}), masked, rows, words, cut, err));
        assert(!mask_parse_reply_rows("MKN 2 " + b0, masked, rows, words, cut, err));
        assert(!mask_parse_reply_rows("MKN 1 " + b0 + " " + b1, masked, rows, words, cut, err));
        assert(!mask_parse_reply_rows("BOGUS", masked, rows, words, cut, err));
    }

    // 3. mask_count_allowed: empty mask and tail bits past n_vocab must not be counted.
    {
        const uint32_t zero[2] = {0u, 0u};
        assert(mask_count_allowed(zero, 2, 50) == 0);

        const uint32_t out_of_vocab[2] = {0u, 1u << 3};  // bit 35
        assert(mask_count_allowed(out_of_vocab, 2, 34) == 0);
        assert(mask_count_allowed(out_of_vocab, 2, 36) == 1);

        const uint32_t all1[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
        assert(mask_count_allowed(all1, 2, 40) == 40);
    }

    // 4. mask_apply_row + mask_allows + mask_argmax (tie-break lowest id, empty -> -1).
    {
        std::vector<float> logits = {10.0f, 5.0f, 5.0f, 99.0f, -2.0f};
        const uint32_t w = (1u << 1) | (1u << 2) | (1u << 4);
        assert(mask_apply_row(logits.data(), 5, &w, 1) == 3);
        assert(logits[0] == kMaskedLogit && logits[3] == kMaskedLogit);
        assert(logits[1] == 5.0f && logits[2] == 5.0f && logits[4] == -2.0f);
        assert(!mask_allows(&w, 1, 0) && mask_allows(&w, 1, 1) && mask_allows(&w, 1, 2) && !mask_allows(&w, 1, 3));
        assert(mask_argmax(logits.data(), 5, &w, 1) == 1);

        const uint32_t empty = 0u;
        assert(mask_argmax(logits.data(), 5, &empty, 1) == -1);
    }

    // 5. mask_cut_accepted.
    {
        const int32_t outv[4] = {10, 20, 999, 30};
        assert(mask_cut_accepted(outv, 3, {999}) == 2);
        assert(mask_cut_accepted(outv, 3, {888}) == 3);
    }

    std::printf("token_mask_test: OK\n");
    return 0;
}
