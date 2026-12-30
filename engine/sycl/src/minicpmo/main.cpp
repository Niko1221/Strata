// Token-ID runner for the OpenBMB MiniCPM-o 5.5 GGUF. Greedy, one request at
// a time. The prompt, continuation and logits options match the q36 oracle.
#include "engine.hpp"
#include "strata/spec/suffix_drafter.hpp"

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
    std::string model, dump, vision, audio, media, draft;
    int width = 0;
    std::vector<int32_t> prompt, force;
    int ctx = 8192, chunk = 4096, n = 64;
    bool serve = false, inspect = false, ignore_eos = false, realtime = false;
};

void generate(Engine& e, const Options& opt, const std::vector<int32_t>& ids, int n, FILE* dump,
              const std::string& media) {
    if (ids.empty() || int(ids.size()) + n > e.context())
        throw std::invalid_argument("Prompt and output do not fit in the context");
    auto start = Clock::now();
    int token = e.prefill(ids, dump, media);
    const double prefill = ms(start);
    auto first = Clock::now();
    const char* reason = "length";
    if (!opt.serve) std::printf("gen:");
    int emitted = 0;
    std::unique_ptr<strata::spec::SuffixDrafter> lookup;
    auto is_end = [&](int id) {
        return !opt.ignore_eos && opt.force.empty() && (id == 248046 || id == 248044 || id == 248101);
    };
    int copies = 0;
    int32_t result[Draft::MaxStep], candidates[Draft::MaxStep];
    int ready = 0, next = 0, cycles = 0, proposed = 0, accepted = 0;
    double proposal_ms = 0, verify_ms = 0;
    for (;;) {
        if (opt.serve) {
            std::printf("T %d\n", token);
            std::fflush(stdout);
        } else std::printf(" %d", token);
        ++emitted;
        if (is_end(token)) {
            reason = "eos";
            break;
        }
        if (emitted == n) break;
        if (e.drafting()) {
            if (!lookup) {
                lookup = std::make_unique<strata::spec::SuffixDrafter>(8, 64, e.context() + 4096);
                for (int id : ids) lookup->append(id);
            }
            lookup->append(token);
            if (next == ready) {
                int rows = std::min(n - emitted, opt.width);
                auto t0 = Clock::now();
                e.commit_pending();
                candidates[0] = token;
                // A matching suffix can propose a continuation without a
                // draft pass. Both sources are always verified by the target.
                if (rows > 1) {
                    const int repeated = lookup->propose(rows - 1, candidates + 1);
                    if (repeated) {
                        rows = 1 + repeated;
                        ++copies;
                    } else
                        rows = e.propose(token, candidates, rows);
                }
                proposal_ms += ms(t0);
                t0 = Clock::now();
                e.window(candidates, rows, result);
                next = 0;
                ready = 1;
                // The last prediction is a bonus token (or the first mismatch).
                // Commit target states only for its input and accepted predecessors.
                while (ready < rows && result[ready - 1] == candidates[ready] && !is_end(result[ready - 1])) ++ready;
                e.rewind(rows - ready);
                verify_ms += ms(t0);
                ++cycles;
                proposed += rows - 1;
                accepted += ready - 1;
            }
            token = result[next++];
        } else {
            token = e.step(size_t(emitted) <= opt.force.size() ? opt.force[emitted - 1] : token, dump);
        }
    }
    const double decode = ms(first);
    if (copies) std::fprintf(stderr, "DSpark lookup %d\n", copies);
    if (cycles)
        std::fprintf(stderr, "DSpark cycles %d proposed %d accepted %d draft %.5f verify %.5f ms\n", cycles, proposed,
                     accepted, proposal_ms / cycles, verify_ms / cycles);
    if (opt.serve)
        std::printf("DONE %d %zu %.3f %.3f %s %d %d 0 0 0 0 0 0.0 %zu 0\n", emitted, ids.size(),
                    prefill, decode, reason, accepted, proposed, ids.size());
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
        // The service sends STOP followed by QUIT on shutdown. On this
        // single-stream pipe a queued stop is already idle when read.
        if (cmd == "STOP") continue;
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
    std::fprintf(stderr, "strata-minicpmo --model FILE [--ctx N] [--chunk N] [--ignore-eos]\n"
                         "    [--dspark FILE [--spec 2..8]]\n"
                         "    [--vision FILE] [--audio FILE] [--media FILE]\n"
                         "    (--check | --serve | --realtime | --tokens IDS [--n N] [--force IDS] [--dump-full-logits FILE])\n"
                         "    Use --tokens - to read a single comma-separated line from stdin.\n");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--speech-worker") {
        speech_worker(argv[2]);
        return 0;
    }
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
        else if (a == "--dspark")
            o.draft = value();
        else if (a == "--spec")
            o.width = number(value(), 2, Draft::MaxStep);
        else if (a == "--vision") o.vision = value();
        else if (a == "--audio") o.audio = value();
        else if (a == "--media") o.media = value();
        else if (a == "--ctx") o.ctx = number(value(), 2, MaxContext);
        else if (a == "--chunk")
            o.chunk = number(value(), 1, 32768);
        else if (a == "--n") o.n = number(value(), 1, MaxContext);
        else if (a == "--tokens") {
            std::string input(value());
            if (input == "-" && !std::getline(std::cin, input))
                throw std::invalid_argument("Expected comma-separated token IDs on stdin");
            o.prompt = parse_ids(input);
        }
        else if (a == "--force") o.force = parse_ids(value());
        else if (a == "--serve") o.serve = true;
        else if (a == "--realtime") o.realtime = true;
        else if (a == "--check") o.inspect = true;
        else if (a == "--ignore-eos") o.ignore_eos = true;
        else if (a == "--dump-full-logits") o.dump = value();
        else throw std::invalid_argument("Unknown option " + std::string(a));
    }
    if (o.width && o.draft.empty()) throw std::invalid_argument("--spec requires --dspark");
    if (!o.draft.empty() && (!o.dump.empty() || !o.force.empty()))
        throw std::invalid_argument("--dspark is only available for greedy generation");
    if (o.width == 0) o.width = 6;
    if (o.realtime && (o.audio.empty() || !o.draft.empty() || o.chunk < 8 || o.ctx < 128 ||
                       o.ignore_eos))
        throw std::invalid_argument("--realtime needs --audio, --ctx >= 128, --chunk >= 8 and no --dspark or "
                                    "--ignore-eos");
    if (o.model.empty() || o.serve + o.inspect + o.realtime + !o.prompt.empty() != 1 ||
        ((o.serve || o.inspect || o.realtime) && (!o.force.empty() || !o.dump.empty() || !o.media.empty()))) {
        usage();
        return 2;
    }
    if (!o.force.empty()) o.n = int(o.force.size()) + 1;
    const int rows = std::min(o.chunk, o.ctx);
    if (!o.draft.empty()) Draft::check_rows(rows);
    if (o.inspect) {
        check_model(o.model);
        Encoders::check(o.vision, o.audio);
        if (!o.draft.empty()) Draft::check(o.draft);
        std::printf("MiniCPM-o 5.5 Q4_K_M: %d layers, %d tokens, %d experts per layer\n", Layers, Vocab, Experts);
        return 0;
    }
    Engine engine(o.model, o.ctx, rows);
    if (o.realtime) {
        realtime(engine, o.audio, o.vision);
        return 0;
    }
    if (!o.draft.empty()) {
        engine.set_draft(o.draft);
        std::fprintf(stderr, "DSpark verification limit %d rows (anchor included)\n", o.width);
    }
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
