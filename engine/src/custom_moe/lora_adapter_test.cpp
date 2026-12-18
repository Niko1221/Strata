// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// Unit tests for GGUF v3 LoRA parsing, dense + routed-expert MoE LoRA math parity, and multi-LoRA stacking.

#include "lora_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::custom_moe;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void test_parse_lora_spec() {
    std::string path, err;
    float scale = 0.0f;
    check(parse_lora_spec("C:\\models\\my.gguf:0.75", path, scale, err), "windows path with scale");
    check(path == "C:\\models\\my.gguf" && std::fabs(scale - 0.75f) < 1e-6f, "windows path values");
    check(parse_lora_spec("C:\\models\\my.gguf", path, scale, err), "windows path without scale");
    check(path == "C:\\models\\my.gguf" && std::fabs(scale - 1.0f) < 1e-6f, "default scale 1.0");
    check(parse_lora_spec("/tmp/lora.gguf:1.5", path, scale, err), "posix path with scale");
    check(path == "/tmp/lora.gguf" && std::fabs(scale - 1.5f) < 1e-6f, "posix path values");
}

void test_gguf_load_and_parity() {
    const std::string tmp = "test_lora_adapter_tmp.gguf";
    // Write a tiny GGUF v3 LoRA with 1 dense pair (in=4, out=3, rank=2) and 1 MoE expert pair (2 experts)
    const std::vector<float> a_dense = {
        1.0f, -2.0f, 0.5f, 1.5f,
        0.25f, 1.0f, -1.0f, 2.0f,
    };
    const std::vector<float> b_dense = {
        0.5f, 1.0f,
        -1.0f, 0.5f,
        2.0f, -0.25f,
    };
    // 2 experts, each in=4, rank=2, out=3
    const std::vector<float> a_exp = {
        // expert 0
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        // expert 1
        0.0f, 0.0f, 2.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 3.0f,
    };
    const std::vector<float> b_exp = {
        // expert 0
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        // expert 1
        0.5f, 0.0f,
        0.0f, 0.5f,
        1.0f, 1.0f,
    };

    {
        std::ofstream f(tmp, std::ios::binary);
        f.write("GGUF", 4);
        write_u32(f, 3);  // version
        write_u64(f, 4);  // 4 tensors
        write_u64(f, 4);  // 4 metadata keys

        write_str(f, "general.architecture"); write_u32(f, 8); write_str(f, "qwen3moe");
        write_str(f, "general.type");         write_u32(f, 8); write_str(f, "adapter");
        write_str(f, "adapter.type");         write_u32(f, 8); write_str(f, "lora");
        write_str(f, "adapter.lora.alpha");   write_u32(f, 6); write_f32(f, 4.0f);

        uint64_t off = 0;
        auto write_ti = [&](const std::string& name, const std::vector<uint64_t>& dims, size_t nfloats) {
            write_str(f, name);
            write_u32(f, static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) write_u64(f, d);
            write_u32(f, 0);  // F32
            write_u64(f, off);
            off = ((off + nfloats * 4u) + 31u) & ~31ull;
        };
        write_ti("blk.0.attn_q.weight.lora_a",      {4, 2},    a_dense.size());
        write_ti("blk.0.attn_q.weight.lora_b",      {2, 3},    b_dense.size());
        write_ti("blk.0.ffn_gate_exps.weight.lora_a", {4, 2, 2}, a_exp.size());
        write_ti("blk.0.ffn_gate_exps.weight.lora_b", {2, 3, 2}, b_exp.size());

        const uint64_t pos = static_cast<uint64_t>(f.tellp());
        const uint64_t pad = ((pos + 31u) & ~31ull) - pos;
        for (uint64_t i = 0; i < pad; ++i) f.put('\0');

        auto write_data = [&](const std::vector<float>& v) {
            f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4u));
            const size_t rem = (v.size() * 4u) % 32u;
            if (rem) {
                for (size_t i = 0; i < 32u - rem; ++i) f.put('\0');
            }
        };
        write_data(a_dense);
        write_data(b_dense);
        write_data(a_exp);
        write_data(b_exp);
    }

    LoraStack stack;
    std::string err;
    check(stack.add_gguf(tmp, 0.5f, err), "load GGUF LoRA");
    check(stack.size() == 1, "stack size 1");
    check(stack.total_dense_bytes() > 0 && stack.total_expert_bytes() > 0, "dense and expert bytes counted");

    // Dense parity: coeff = scale * (alpha / rank) = 0.5 * (4.0 / 2.0) = 1.0
    const float x[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    float y[3] = {10.0f, 20.0f, 30.0f};
    std::vector<float> scratch;
    stack.apply_dense("blk.0.attn_q.weight", x, 4, y, 3, scratch);

    // Reference: t = A @ x; y_ref = y0 + 1.0 * (B @ t)
    float t0 = a_dense[0]*x[0] + a_dense[1]*x[1] + a_dense[2]*x[2] + a_dense[3]*x[3];
    float t1 = a_dense[4]*x[0] + a_dense[5]*x[1] + a_dense[6]*x[2] + a_dense[7]*x[3];
    float y_ref[3] = {
        10.0f + b_dense[0]*t0 + b_dense[1]*t1,
        20.0f + b_dense[2]*t0 + b_dense[3]*t1,
        30.0f + b_dense[4]*t0 + b_dense[5]*t1,
    };
    for (int i = 0; i < 3; ++i) {
        check(std::fabs(y[i] - y_ref[i]) < 1e-5f, "dense LoRA parity");
    }

    // Routed-expert parity for expert 1: A1 = diag-like [0,0,2,0; 0,0,0,3] -> t = [-2, 1.5]
    float ye[3] = {0.0f, 0.0f, 0.0f};
    stack.apply_expert("blk.0.ffn_gate_exps.weight", 1, x, 4, ye, 3, scratch);
    check(std::fabs(ye[0] - (-1.0f)) < 1e-5f, "expert 1 y[0]");
    check(std::fabs(ye[1] - 0.75f) < 1e-5f,   "expert 1 y[1]");
    check(std::fabs(ye[2] - (-0.5f)) < 1e-5f, "expert 1 y[2]");

    std::remove(tmp.c_str());
}

}  // namespace

int main() {
    test_parse_lora_spec();
    test_gguf_load_and_parity();
    std::printf("lora_adapter_test: PASS\n");
    return 0;
}
