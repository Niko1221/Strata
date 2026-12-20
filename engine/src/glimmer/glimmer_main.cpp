// engine/src/glimmer/glimmer_main.cpp - CLI & --serve-stdio runner for Muse-Glimmer 1.5 GGUF

#include "glimmer_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::glimmer;

bool parse_int_array(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    out.clear();
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t lb = json.find('[', kpos);
    const size_t rb = json.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace((unsigned char)*p) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        long v = std::strtol(p, &next, 10);
        if (next == p) return false;
        out.push_back(static_cast<int32_t>(v));
        p = next;
    }
    return !out.empty();
}

bool get_json_num(const std::string& json, const std::string& key, double& out) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace((unsigned char)*p)) ++p;
    if (!*p || (*p != '-' && !std::isdigit((unsigned char)*p))) return false;
    char* end = nullptr;
    out = std::strtod(p, &end);
    return end != p;
}

bool get_json_bool(const std::string& json, const std::string& key, bool def) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return def;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return def;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace((unsigned char)*p)) ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--gpus 1|2] [--capacity N]\n"
              << "                 [--kv fp16|q8_0|q5_0|q4_0] [--ids 200000,1,...] [--max-tokens N] [--temp T] [--serve-stdio]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string draft_path;
        int gpus = 1;
        int capacity = 4096;
        int max_tokens = 128;
        bool serve_stdio = false;
        std::string kv_arg = "fp16";
        std::vector<int32_t> cli_ids;
        SampleOptions cli_opts;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
            else if (a == "--gpus" && i + 1 < argc) gpus = std::stoi(argv[++i]);
            else if ((a == "--capacity" || a == "--max-context") && i + 1 < argc) capacity = std::stoi(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (a == "--kv" && i + 1 < argc) kv_arg = argv[++i];
            else if (a == "--temp" && i + 1 < argc) cli_opts.temperature = std::stof(argv[++i]);
            else if (a == "--serve-stdio") serve_stdio = true;
            else if (a == "--ids" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) cli_ids.push_back(std::stoi(tok));
                }
            } else if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            } else {
                std::cerr << "Unknown argument: " << a << "\n";
                print_usage();
                return 2;
            }
        }

        if (model_path.empty()) {
            print_usage();
            return 2;
        }

        KvMode kv_mode = KvMode::Fp16;
        if (kv_arg == "q8_0" || kv_arg == "q8" || kv_arg == "Q8_0" || kv_arg == "Q8") kv_mode = KvMode::Q8_0;
        else if (kv_arg == "q5_0" || kv_arg == "q5" || kv_arg == "Q5_0" || kv_arg == "Q5") kv_mode = KvMode::Q5_0;
        else if (kv_arg == "q4_0" || kv_arg == "q4" || kv_arg == "Q4_0" || kv_arg == "Q4") kv_mode = KvMode::Q4_0;
        else if (kv_arg != "fp16" && kv_arg != "f16" && kv_arg != "FP16" && kv_arg != "F16") {
            std::cerr << "Unknown --kv value: " << kv_arg << " (expected fp16, f16, q8_0, q8, q5_0, q5, q4_0, or q4)\n";
            return 2;
        }

        GlimmerEngine engine(model_path, draft_path, gpus, capacity, kv_mode);
        for (int d = 0; d < gpus; ++d) {
            std::fprintf(stderr, "rank %d device bytes %zu (%.2f GiB)\n",
                         d, engine.device_bytes(d), engine.device_bytes(d) / (1024.0 * 1024.0 * 1024.0));
        }

        if (serve_stdio) {
            std::cout << "{\"ready\":true,\"capacity\":" << capacity << "}" << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                std::vector<int32_t> ids;
                if (!parse_int_array(line, "ids", ids)) {
                    std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
                    continue;
                }
                double v = 0.0;
                int lim = max_tokens;
                if (get_json_num(line, "max_tokens", v)) lim = static_cast<int>(v);
                SampleOptions opts;
                if (get_json_num(line, "temperature", v)) opts.temperature = static_cast<float>(v);
                if (get_json_num(line, "top_k", v)) opts.top_k = static_cast<int>(v);
                if (get_json_num(line, "top_p", v)) opts.top_p = static_cast<float>(v);
                if (get_json_num(line, "min_p", v)) opts.min_p = static_cast<float>(v);
                if (get_json_num(line, "seed", v)) opts.seed = static_cast<uint64_t>(v);
                const bool stream = get_json_bool(line, "stream", false);
                const bool feedback = get_json_bool(line, "feedback", false);
                const bool reuse = get_json_bool(line, "reuse", true);

                RunStats stats;
                auto gen = engine.generate(ids, lim, opts, reuse, stats,
                    [&](const std::vector<int32_t>& delta) -> bool {
                        if (!stream) return true;
                        std::cout << "{\"delta\":[";
                        for (size_t i = 0; i < delta.size(); ++i) {
                            if (i) std::cout << ",";
                            std::cout << delta[i];
                        }
                        std::cout << "]}" << std::endl;
                        if (feedback) {
                            std::string fb;
                            if (!std::getline(std::cin, fb) || fb == "stop") return false;
                        }
                        return true;
                    });

                std::cout << "{\"ids\":[";
                for (size_t i = 0; i < gen.size(); ++i) {
                    if (i) std::cout << ",";
                    std::cout << gen[i];
                }
                std::cout << "],\"n\":" << stats.prompt_tokens
                          << ",\"cached_tokens\":" << stats.cached_tokens
                          << ",\"setup_s\":" << stats.setup_s
                          << ",\"pp_s\":" << stats.pp_s
                          << ",\"seconds\":" << stats.decode_s
                          << ",\"rounds\":" << stats.rounds
                          << ",\"ms\":" << (stats.rounds > 0 ? stats.decode_s * 1000.0 / stats.rounds : 0.0)
                          << ",\"tok_s\":" << stats.tok_s
                          << ",\"wall_s\":" << stats.wall_s << "}" << std::endl;
            }
            return 0;
        }

        if (cli_ids.empty()) cli_ids = {engine.config().bos_id};
        RunStats stats;
        auto gen = engine.generate(cli_ids, max_tokens, cli_opts, false, stats);
        std::printf("prompt=%d generated=%d pp_s=%.4f decode_s=%.4f tok_s=%.2f wall_s=%.4f\nids:",
                    stats.prompt_tokens, stats.generated_tokens, stats.pp_s, stats.decode_s,
                    stats.tok_s, stats.wall_s);
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
