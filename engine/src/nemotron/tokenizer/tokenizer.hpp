// tokenizer: GPT-2 byte-level BPE tokenizer of a Nemotron 3.5 Lightning GGUF
// src/nemotron/nemotron_tokenizer.hpp - GPT-2 byte-level BPE tokenizer of a Nemotron 3.5 Lightning GGUF
// (tokenizer.ggml.model = gpt2, tokenizer.ggml.pre = pixtral -> tekken-style pre-split, ignore_merges).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

class Tokenizer {
public:
    /// Reads tokenizer.ggml.tokens / .merges from the GGUF. Returns "" on success, else the reason.
    std::string init(const GgufFile& f);
    /// Text -> token ids (no BOS: the model's add_bos_token is false).
    std::vector<int32_t> encode(const std::string& text) const;
    /// Token ids -> text (invalid UTF-8 bytes are kept as-is).
    std::string decode(const std::vector<int32_t>& ids) const;
    /// One token's bytes (the piece after byte-level decoding).
    std::string piece_bytes(int32_t id) const;
    /// Id of a literal token piece (e.g. "<|im_end|>"), or -1.
    int32_t token_id(const std::string& piece) const;

    size_t vocab_size() const { return id_to_piece_.size(); }

private:
    void presplit(const std::string& text, std::vector<std::string>& out) const;
    std::vector<int32_t> encode_piece(const std::string& piece) const;

    std::vector<std::string> id_to_piece_;         // raw GPT-2 byte-level strings per id
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;  // "a b" -> rank
    // byte <-> unicode char (GPT-2 bytes_to_unicode)
    std::unordered_map<uint8_t, std::string> byte_to_char_;
    std::unordered_map<std::string, uint8_t> char_to_byte_;
};

}  // namespace strata::nemotron
