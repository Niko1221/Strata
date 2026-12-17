#include "strata_dense.h"
#include "codec.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char *operation) {
    if (!ok) throw std::runtime_error(std::string(operation) + " " + sd_last_error());
}

void formats() {
    using namespace dense;
    check(sd_stride(142, 128) == 34 && !sd_stride(142, 127), "PQ2 layout");
    check(sd_stride(143, 256) == 56 && !sd_stride(143, 129), "PTQ1 layout");
    check(!sd_valid_span(0, 4, 1, UINT64_MAX - 5, 16, UINT64_MAX), "overflow");
    check(!sd_valid_span(8, 128, 1, 0, 135, 1000), "short row");
    const uint8_t half_subnormal[] = {1, 0};
    check(half_value(half_subnormal) == std::ldexp(1.0f, -24), "subnormal");
    uint8_t pq[34] = {0, 0x3c};
    std::fill(pq + 2, pq + 34, 0xe4);
    uint8_t pt[28] = {};
    pt[27] = 0x3c;
    for (int i = 0; i < 26; ++i) pt[i] = uint8_t(29 * i);
    for (int i = 0; i < 128; ++i) check(unpack<142>(pq, i) == i % 4 - 1, "PQ2 value");
    int i = 0, plane_start = 0;
    for (int n : {16, 8, 2}) {
        for (int place = 0, pow = 1; place < (n == 2 ? 4 : 5); ++place, pow *= 3)
            for (int j = 0; j < n; ++j) {
                const int digit = (int(pt[plane_start + j]) * pow * 3 / 256) % 3;
                check(unpack<143>(pt, i++) == digit - 1, "PTQ1 value");
            }
        plane_start += n;
    }
    check(i == 128, "trit count");
}

struct Fixture {
    struct Entry {
        std::string name;
        int type, cols, rows;
        uint64_t offset, bytes;
    };
    std::filesystem::path folder;
    std::string filename;
    std::vector<Entry> entries;

    Fixture(bool identity = false) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        folder = std::filesystem::temp_directory_path() / ("strata-dense-" + std::to_string(stamp));
        check(std::filesystem::create_directory(folder), "create fixture directory");
        auto file = folder / "weights.bin";
        const auto utf8 = file.u8string();
        filename.assign(utf8.begin(), utf8.end());
        std::ofstream out(file, std::ios::binary);
        auto add = [&](const char *name, int type, int cols, int rows = 1) {
            const auto n = sd_stride(type, cols) * rows;
            entries.push_back({std::string(name) + ".weight", type, cols, rows, uint64_t(out.tellp()), n});
            std::vector<uint8_t> bytes(n);
            if (type == 0 || type == 1 || type == 30) {
                for (int i = 0; i < cols * rows; ++i) {
                    if (type == 0) {
                        float f = rows == 1 ? 1.f : float(std::sin(i * 0.49) * 0.05);
                        std::memcpy(bytes.data() + 4 * i, &f, 4);
                    } else bytes[2 * i + 1] = type == 1 ? 0x3c : 0x3f;
                }
            } else {
                for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 37 + i / 5);
                for (size_t i = type == 143 ? 26 : 0; i < n; i += type == 143 ? 28 : 34) {
                    bytes[i] = 0;
                    bytes[i + 1] = type == 8 ? 0x0c : 0x28;
                }
            }
            if (identity && rows > 1 && (type == 0 || type == 8) && std::string(name) != "token_embd")
                std::fill(bytes.begin(), bytes.end(), 0);
            out.write(reinterpret_cast<const char *>(bytes.data()), n);
        };
        add("token_embd", 0, 128, 13);
        add("output_norm", 0, 128);
        add("blk.0.attn_norm", 0, 128);
        add("blk.0.attn_q", 142, 128, 128);
        add("blk.0.attn_k", 143, 128, 64);
        add("blk.0.attn_v", 8, 128, 64);
        add("blk.0.attn_q_norm", 30, 32);
        add("blk.0.attn_k_norm", 1, 32);
        add("blk.0.attn_output", 0, 128, 128);
        add("blk.0.ffn_norm", 0, 128);
        add("blk.0.ffn_gate", 143, 128, 256);
        add("blk.0.ffn_up", 142, 128, 256);
        add("blk.0.ffn_down", 8, 256, 128);
        if (identity) {
            const auto first = entries;
            for (int layer : {1, 2}) {
                for (size_t j = 2; j < first.size(); ++j) {
                    const auto &e = first[j];
                    auto name = e.name.substr(0, e.name.size() - 7);
                    name[4] = char('0' + layer);
                    add(name.c_str(), e.type, e.cols, e.rows);
                }
            }
        }
        check(bool(out), "write fixture");
    }
    ~Fixture() {
        std::error_code ec;
        std::filesystem::remove(folder / "weights.bin", ec);
        std::filesystem::remove(folder, ec);
    }
    std::vector<float> evaluate(int device, int first = -1, int last = 0, float alpha = 0, int second = 0) const {
        sd_config cfg{13, 128, first < 0 ? 1 : 3, 256, 4, 2, 32, 5, device, 1e-6f, 10000.0f};
        std::unique_ptr<void, decltype(&sd_destroy)> h(sd_create(&cfg, filename.c_str()), &sd_destroy);
        check(h != nullptr, "create");
        check(sd_ready(h.get()) < 0, "incomplete model accepted");
        check(sd_tensor(h.get(), "token_embd.weight", 0, 128, 13, 0, 128 * 13 * 4, 1) < 0, "unknown flags");
        for (const auto &e : entries)
            check(!sd_tensor(h.get(), e.name.c_str(), e.type, e.cols, e.rows, e.offset, e.bytes, 0), "register");
        check(!sd_ready(h.get()), "load");
        float u[256]{};
        u[0] = u[128 + second] = 1;
        auto set = [&](int l, int r, int count, float strength) {
            return sd_set_projection(h.get(), l, r, u, count, strength);
        };
        if (first > 0) check(!set(first, last, 128 * (last - first + 1), alpha), "set projection");
        check(set(0,1,128,1) && set(2,1,128,1) && set(4,4,128,1) && set(1,1,127,1)
              && set(1,1,128,NAN) && set(1,1,128,-1) && set(1,1,128,2)
              && sd_set_projection(h.get(),1,1,nullptr,128,1), "invalid parameters");
        for (float bad : {0.f, 2.f, NAN, INFINITY}) {
            u[0] = bad;
            check(set(1,1,128,1) < 0, "invalid direction");
        }
        u[0] = 1;
        std::vector<float> logits(cfg.context * cfg.vocab);
        check(sd_step(h.get(), cfg.vocab, logits.data(), cfg.vocab) < 0, "vocabulary bound");
        for (int i = 0; i < cfg.context; ++i)
            check(!sd_step(h.get(), i + 1, logits.data() + cfg.vocab * i, cfg.vocab), "step");
        check(sd_step(h.get(), 0, logits.data(), cfg.vocab) < 0, "context bound");
        check(!sd_reset(h.get()), "reset");
        check(set(1,1,128,1) < 0, "projection lock after reset");
        float replay[13];
        check(!sd_step(h.get(), 1, replay, cfg.vocab), "first after reset");
        for (int i = 0; i < cfg.vocab; ++i) check(replay[i] == logits[i], "stale history");
        return logits;
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        check(sd_abi_version() == 1, "ABI");
        formats();
        Fixture identity(true);
        for (int dev : {-1, argc == 2 ? std::stoi(argv[1]) : -2}) {
            if (dev == -2) continue;
            auto run = [&](int l, int r, float alpha, int second = 0) {
                return identity.evaluate(dev, l, r, alpha, second);
            };
            auto off = run(0,0,0), once = run(3,3,1), both = run(2,3,1,1);
            check(off == run(1,2,0) && off != once, "OFF mismatch or inactive");
            check(once == run(2,3,1) && once == run(1,1,1), "idempotence or range");
            check(both != once && both != off && run(2,2,0.5f) != once, "layer directions");
            auto ref = identity.evaluate(-1,2,3,1,1);
            for (size_t j = 0; j < ref.size(); ++j) check(std::abs(ref[j]-both[j]) < 0.0002f, "projected parity");
            std::cout << "Projection checks passed device " << dev << '\n';
        }
        Fixture f;
        const auto reference = f.evaluate(-1);
        if (argc == 2) {
            check(sd_has_cuda(), "CUDA unavailable");
            const auto gpu = f.evaluate(std::stoi(argv[1]));
            float max_error = 0;
            for (size_t i = 0; i < reference.size(); ++i) {
                max_error = std::max(max_error, std::abs(reference[i] - gpu[i]));
                check(max_error <= 0.0002f, "CUDA mismatch");
            }
            std::cout << "GPU " << argv[1] << " max absolute logit error " << max_error << '\n';
        }
        std::cout << "Dense decoder fixture passed with " << reference.size() << " logits\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
