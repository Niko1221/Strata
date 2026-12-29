// Token-ID runner for the OpenBMB MiniCPM-o 5.5 GGUF. Greedy, one request at
// a time. The prompt, continuation and logits options match the q36 oracle.
#include "engine.hpp"

#include <charconv>
#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>

namespace {
using namespace strata::minicpmo;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int number(std::string_view s, int lo, int hi) {
    int n;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size() || n < lo || n > hi)
        throw std::invalid_argument("Invalid or out-of-range integer");
    return n;
}
std::vector<int32_t> parse_ids(std::string_view s) {
    std::vector<int32_t> result;
    while (true) {
        auto i = s.find(',');
        if (result.size() >= MaxContext) throw std::invalid_argument("Token list too long");
        result.push_back(number(s.substr(0, i), 0, Vocab - 1));
        if (i == s.npos) return result;
        s.remove_prefix(i + 1);
    }
}
struct Options {
    std::string model, dump, vision, audio, media, dump_media;
    std::vector<int32_t> prompt, force;
    int ctx = 8192, chunk = 4096, n = 64;
    bool serve = false, inspect = false, ignore_eos = false;
};

void generate(Engine& e, const Options& opt, const std::vector<int32_t>& ids, int n, FILE* dump,
              const std::string& media) {
    if (ids.empty() || int(ids.size()) + n > e.context())
        throw std::invalid_argument("Prompt and output do not fit in the context");
    auto start = Clock::now();
    int token = e.prefill(ids, dump, media, opt.dump_media);
    const double prefill = ms(start);
    auto first = Clock::now();
    const char* reason = "length";
    if (!opt.serve) std::printf("gen:");
    int emitted = 0;
    for (;;) {
        if (opt.serve) {
            std::printf("T %d\n", token);
            std::fflush(stdout);
        } else std::printf(" %d", token);
        ++emitted;
        if (!opt.ignore_eos && opt.force.empty() && (token == 248046 || token == 248044 || token == 248101)) {
            reason = "eos";
            break;
        }
        if (emitted == n) break;
        token = e.step(size_t(emitted) <= opt.force.size() ? opt.force[emitted - 1] : token, dump);
    }
    const double decode = ms(first);
    if (opt.serve)
        std::printf("DONE %d %zu %.3f %.3f %s 0 0 0 0 0 0 0 0.0 %zu 0\n", emitted, ids.size(),
                    prefill, decode, reason, ids.size());
    else
        std::printf("\n");
    std::fflush(stdout);
    std::fprintf(stderr, "MiniCPM-o: input %zu, output %d, prefill %.3f ms, decode %.3f ms, stop %s\n",
                 ids.size(), emitted, prefill, decode, reason);
}

void serve(Engine& e, const Options& opts) {
    std::printf("READY %d\n", e.context());
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream request(line);
        std::string cmd, count, input, extra, media;
        request >> cmd;
        if (cmd == "QUIT" || cmd == "EXIT") return;
        try {
            if ((cmd != "GEN" && cmd != "GENI") || !(request >> count) ||
                (cmd == "GENI" && !(request >> media)) || !(request >> input) || (request >> extra))
                throw std::invalid_argument("Expected GEN count ids or GENI count file ids");
            generate(e, opts, parse_ids(input), number(count, 1, e.context()), nullptr, media);
        } catch (const std::invalid_argument& error) {
            std::printf("ERR %s\n", error.what());
            std::fflush(stdout);
        }
    }
}
void usage() {
    std::fprintf(stderr,
        "strata-minicpmo --model FILE [--ctx N] [--chunk N] [--ignore-eos]\n"
        "    [--vision FILE] [--audio FILE] [--media FILE] [--dump-embeddings FILE]\n"
        "    (--check | --serve | --tokens IDS [--n N] [--force IDS] [--dump-full-logits FILE])\n"
        "    Use --tokens - to read a single comma-separated line from stdin.\n");
}
} // namespace

int main(int argc, char** argv) try {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view a(argv[i]);
        auto value = [&]() {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + std::string(a));
            return argv[i];
        };
        if (a == "--help") { usage(); return 0; }
        if (a == "--families") { std::puts("minicpmo55"); return 0; }
        if (a == "--model") o.model = value();
        else if (a == "--vision") o.vision = value();
        else if (a == "--audio") o.audio = value();
        else if (a == "--media") o.media = value();
        else if (a == "--dump-embeddings") o.dump_media = value();
        else if (a == "--ctx") o.ctx = number(value(), 2, MaxContext);
        else if (a == "--chunk") o.chunk = number(value(), 1, 4096);
        else if (a == "--n") o.n = number(value(), 1, MaxContext);
        else if (a == "--tokens") {
            std::string input(value());
            if (input == "-" && !std::getline(std::cin, input))
                throw std::invalid_argument("Expected comma-separated token IDs on stdin");
            o.prompt = parse_ids(input);
        }
        else if (a == "--force") o.force = parse_ids(value());
        else if (a == "--serve") o.serve = true;
        else if (a == "--check") o.inspect = true;
        else if (a == "--ignore-eos") o.ignore_eos = true;
        else if (a == "--dump-full-logits") o.dump = value();
        else throw std::invalid_argument("Unknown option " + std::string(a));
    }
    if (o.model.empty() || o.serve + o.inspect + !o.prompt.empty() != 1 ||
        (!o.dump_media.empty() && o.media.empty()) ||
        ((o.serve || o.inspect) && (!o.force.empty() || !o.dump.empty() || !o.media.empty()))) {
        usage();
        return 2;
    }
    if (!o.force.empty()) o.n = int(o.force.size()) + 1;
    if (o.inspect) {
        check_model(o.model);
        std::printf("MiniCPM-o 5.5 Q4_K_M: %d layers, %d tokens, %d experts per layer\n", Layers, Vocab, Experts);
        return 0;
    }
    Engine engine(o.model, o.ctx, std::min(o.chunk, o.ctx));
    if (!o.vision.empty() || !o.audio.empty()) engine.set_encoders(o.vision, o.audio);
    if (o.serve) {
        serve(engine, o);
    } else {
        std::unique_ptr<FILE, decltype(&std::fclose)> fp(
            o.dump.empty() ? nullptr : std::fopen(o.dump.c_str(), "wb"), std::fclose);
        if (!o.dump.empty() && !fp) throw std::runtime_error("Cannot open logit output");
        generate(engine, o, o.prompt, o.n, fp.get(), o.media);
        if (fp && std::fflush(fp.get())) throw std::runtime_error("Cannot flush logit output");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "strata-minicpmo: %s\n", e.what());
    return 1;
}
